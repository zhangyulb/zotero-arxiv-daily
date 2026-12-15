from tenacity import retry, retry_if_exception, wait_exponential, stop_after_attempt
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal, Optional, TypeVar, cast
from datetime import datetime
import re
import tiktoken
from openai import OpenAI
from openai.types.chat import ChatCompletionMessageParam
from openai.types.responses import ResponseInputParam
from loguru import logger
import json

from .canonical import (
    clean_zotero_note,
    is_generic_arxiv_tag,
    is_substantive_zotero_note,
)

RawPaperItem = TypeVar('RawPaperItem')


def _is_retryable_llm_error(exc: BaseException) -> bool:
    if isinstance(exc, ValueError):
        return False
    status_code = getattr(exc, "status_code", None)
    if isinstance(status_code, int) and 400 <= status_code < 500 and status_code not in (408, 409, 429):
        return False
    return True


def _request_llm(
    openai_client: OpenAI,
    llm_params: Mapping[str, Any],
    messages: Sequence[Mapping[str, Any]],
) -> str:
    api_mode = llm_params.get("api_mode", "chat_completion")
    generation_kwargs: dict[str, Any] = dict(llm_params.get("generation_kwargs", {}))

    if api_mode == "chat_completion":
        chat_messages = cast(list[ChatCompletionMessageParam], list(messages))
        response: Any = openai_client.chat.completions.create(
            messages=chat_messages,
            **generation_kwargs,
        )
        return str(response.choices[0].message.content or "")

    if api_mode == "response":
        max_tokens = generation_kwargs.pop("max_tokens", None)
        if max_tokens is not None and "max_output_tokens" not in generation_kwargs:
            generation_kwargs["max_output_tokens"] = max_tokens
        response_input = cast(ResponseInputParam, list(messages))
        response = openai_client.responses.create(
            input=response_input,
            **generation_kwargs,
        )
        return str(response.output_text)

    raise ValueError(
        f"Unsupported llm.api_mode: {api_mode}. "
        "Expected 'chat_completion' or 'response'."
    )


@dataclass
class ZoteroNeighbor:
    key: str
    title: str
    date_added: str
    similarity: float


@dataclass
class Paper:
    source: str
    title: str
    authors: list[str]
    abstract: str
    url: str
    pdf_url: Optional[str] = None
    full_text: Optional[str] = None
    tldr: Optional[str] = None
    affiliations: Optional[list[str]] = None
    score: Optional[float] = None
    has_failures: bool = False
    item_kind: Literal["paper", "blog", "companion_pair"] = "paper"
    source_id: Optional[str] = None
    source_name: Optional[str] = None
    trust_tier: Optional[int] = None
    published: Optional[str] = None
    doi: Optional[str] = None
    canonical_id: Optional[str] = None
    linked_arxiv_ids: list[str] = field(default_factory=list)
    companion_url: Optional[str] = None
    companion_title: Optional[str] = None
    lane: Literal["core", "tail_rescue", "blog"] = "core"
    track_score: Optional[float] = None
    zotero_neighbors: list[ZoteroNeighbor] = field(default_factory=list)
    action: Optional[Literal["Deep-Read", "Save-to-Inbox", "Skim"]] = None
    theme: Optional[str] = None
    mechanism: Optional[str] = None
    evidence_and_caveats: Optional[str] = None
    zotero_delta: Optional[str] = None

    @retry(
        retry=retry_if_exception(_is_retryable_llm_error),
        wait=wait_exponential(multiplier=1, min=4, max=30),
        stop=stop_after_attempt(3),
        reraise=True,
    )
    def _generate_tldr_with_llm(self, openai_client:OpenAI,llm_params:dict) -> str:
        lang = llm_params.get('language', 'English')
        is_blog = self.item_kind == "blog"
        doc_phrase = "an article" if is_blog else "a paper"
        system_doc = "technical article" if is_blog else "scientific paper"
        prompt = f"Given the following information of {doc_phrase}, generate a one-sentence TLDR summary in {lang}:\n\n"
        if self.title:
            prompt += f"Title:\n {self.title}\n\n"

        if self.abstract:
            prompt += f"Abstract: {self.abstract}\n\n"

        if self.full_text:
            prompt += f"Preview of main content:\n {self.full_text}\n\n"

        if not self.full_text and not self.abstract:
            logger.warning(f"Neither full text nor abstract is provided for {self.url}")
            return "Failed to generate TLDR. Neither full text nor abstract is provided"
        
        # use gpt-4o tokenizer for estimation
        enc = tiktoken.encoding_for_model("gpt-4o")
        prompt_tokens = enc.encode(prompt)
        prompt_tokens = prompt_tokens[:4000]  # truncate to 4000 tokens
        prompt = enc.decode(prompt_tokens)
        
        tldr = _request_llm(
            openai_client,
            llm_params,
            [
                {
                    "role": "system",
                    "content": f"You are an assistant who perfectly summarizes {system_doc}, and gives the core idea of the {'article' if is_blog else 'paper'} to the user. Your answer should be in {lang}.",
                },
                {"role": "user", "content": prompt},
            ],
        )
        return tldr
    
    def generate_tldr(self, openai_client:OpenAI,llm_params:dict) -> str:
        try:
            tldr = self._generate_tldr_with_llm(openai_client,llm_params)
            self.tldr = tldr
            return tldr
        except Exception as e:
            logger.warning(f"Failed to generate tldr of {self.url}: {e}")
            self.has_failures = True
            tldr = self.abstract
            self.tldr = tldr
            return tldr

    @retry(
        retry=retry_if_exception(_is_retryable_llm_error),
        wait=wait_exponential(multiplier=1, min=4, max=30),
        stop=stop_after_attempt(3),
        reraise=True,
    )
    def _generate_affiliations_with_llm(self, openai_client:OpenAI,llm_params:dict) -> Optional[list[str]]:
        if self.full_text is not None:
            doc_phrase = "an article" if self.item_kind == "blog" else "a paper"
            prompt = f"Given the beginning of {doc_phrase}, extract the affiliations of the authors in a python list format, which is sorted by the author order. If there is no affiliation found, return an empty list '[]':\n\n{self.full_text}"
            # use gpt-4o tokenizer for estimation
            enc = tiktoken.encoding_for_model("gpt-4o")
            prompt_tokens = enc.encode(prompt)
            prompt_tokens = prompt_tokens[:2000]  # truncate to 2000 tokens
            prompt = enc.decode(prompt_tokens)
            affiliations = _request_llm(
                openai_client,
                llm_params,
                [
                    {
                        "role": "system",
                        "content": f"You are an assistant who perfectly extracts affiliations of authors from {doc_phrase}. You should return a python list of affiliations sorted by the author order, like [\"TsingHua University\",\"Peking University\"]. If an affiliation is consisted of multi-level affiliations, like 'Department of Computer Science, TsingHua University', you should return the top-level affiliation 'TsingHua University' only. Do not contain duplicated affiliations. If there is no affiliation found, you should return an empty list [ ]. You should only return the final list of affiliations, and do not return any intermediate results.",
                    },
                    {"role": "user", "content": prompt},
                ],
            )

            match = re.search(r'\[.*?\]', affiliations, flags=re.DOTALL)
            if match is None:
                raise AttributeError("No list found in LLM output")
            affiliations_str = match.group(0)
            try:
                affiliations = json.loads(affiliations_str)
            except json.JSONDecodeError:
                import ast
                parsed = ast.literal_eval(affiliations_str)
                if not isinstance(parsed, list):
                    raise
                affiliations = parsed
            affiliations = list(set(affiliations))
            affiliations = [str(a) for a in affiliations]

            return affiliations
    
    def generate_affiliations(self, openai_client:OpenAI,llm_params:dict) -> Optional[list[str]]:
        try:
            affiliations = self._generate_affiliations_with_llm(openai_client,llm_params)
            self.affiliations = affiliations
            return affiliations
        except Exception as e:
            logger.warning(f"Failed to generate affiliations of {self.url}: {e}")
            self.has_failures = True
            self.affiliations = None
            return None


@dataclass
class RankedDigest:
    core_papers: list[Paper]
    tail_rescues: list[Paper]
    blog_posts: list[Paper]
    all_ranked: list[Paper]
    arxiv_score_percentiles: dict[str, float]


@dataclass
class CorpusPaper:
    title: str
    abstract: str
    added_date: datetime
    paths: list[str]
    key: str = ""
    item_type: str = "preprint"
    url: str = ""
    doi: str = ""
    tags: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def embedding_text(self) -> str:
        """Build E2_clean embedding text from title, abstract, substantive notes, and user tags."""
        title = (self.title or "").strip()
        abstract = (self.abstract or "").strip()

        parts: list[str] = []
        if title and abstract:
            parts.append(f"{title}\n\n{abstract}")
        elif title:
            parts.append(title)
        elif abstract:
            parts.append(abstract)

        seen_notes: set[str] = set()
        substantive_notes: list[str] = []
        for raw_note in self.notes:
            cleaned = clean_zotero_note(raw_note)
            if cleaned and is_substantive_zotero_note(cleaned) and cleaned not in seen_notes:
                seen_notes.add(cleaned)
                substantive_notes.append(cleaned)
        if substantive_notes:
            notes_text = "\n".join(substantive_notes)[:1500]
            parts.append(f"Notes: {notes_text}")

        seen_tags: set[str] = set()
        clean_tags: list[str] = []
        for raw_tag in self.tags:
            tag = raw_tag.strip() if isinstance(raw_tag, str) else ""
            if tag and not is_generic_arxiv_tag(tag) and tag not in seen_tags:
                seen_tags.add(tag)
                clean_tags.append(tag)
        if clean_tags:
            parts.append(f"Tags: {', '.join(clean_tags)}")

        return "\n\n".join(parts)