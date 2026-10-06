from typing import Dict, List

from cast_ollama.config import Config


class RandomChunker:
    def __init__(
        self,
        chunk_size: int = Config.CHUNK_SIZE,
        overlap_percentage: int = Config.OVERLAP_PERCENTAGE,
    ):
        self.chunk_size = chunk_size
        self.overlap_percentage = overlap_percentage

    def chunk(self, code: str) -> List[Dict]:
        chunks = []
        if self.chunk_size <= 0:
            raise ValueError("chunk_size must be positive")
        overlap_size = int(self.chunk_size * self.overlap_percentage / 100)
        step = self.chunk_size - overlap_size
        if step <= 0:
            raise ValueError("overlap_percentage must be less than 100")
        start = 0
        code_length = len(code)

        while start < code_length:
            end = min(start + self.chunk_size, code_length)
            chunk_content = code[start:end]

            start_line = code.count("\n", 0, start) + 1
            end_line = code.count("\n", 0, end) + 1
            if end > start and code[end - 1] == "\n":
                end_line -= 1

            chunks.append(
                {
                    "content": chunk_content,
                    "start_line": start_line,
                    "end_line": end_line,
                    "char_start": start,
                    "char_end": end,
                }
            )

            if end >= code_length:
                break
            start += step

        return chunks
