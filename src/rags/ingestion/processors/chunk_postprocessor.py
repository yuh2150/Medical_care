from typing import List

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter


class ChunkPostProcessor:
    def __init__(self, tokenizer, splitter: RecursiveCharacterTextSplitter, max_tokens: int) -> None:
        self.tokenizer = tokenizer
        self.splitter = splitter
        self.max_tokens = max_tokens

    def process(self, docs: List[Document], source: str) -> List[Document]:
        final_docs: List[Document] = []

        for idx, doc in enumerate(docs):
            num_tokens = len(
                self.tokenizer.encode(doc.page_content, add_special_tokens=False)
            )

            if num_tokens > self.max_tokens:
                sub_docs = self.splitter.split_documents([doc])
            else:
                sub_docs = [doc]

            for sub_idx, sub_doc in enumerate(sub_docs):
                sub_doc.metadata = {
                    **(sub_doc.metadata or {}),
                    "source": source,
                    "doc_id": source,
                    "chunk_index": len(final_docs),
                    "parent_chunk_index": idx,
                    "sub_chunk_index": sub_idx,
                    "token_count": len(
                        self.tokenizer.encode(
                            sub_doc.page_content,
                            add_special_tokens=False,
                        )
                    ),
                }
                final_docs.append(sub_doc)

        return final_docs