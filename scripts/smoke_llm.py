"""用 Claude 連打兩次相同的 system 前綴，確認 prompt cache 有寫入、第二次有命中。

需要 .env 的 ANTHROPIC_API_KEY。用法：uv run python scripts/smoke_llm.py
"""

import os
import sys

from llm import complete, get_settings, load_prompt


def main() -> int:
    if not os.getenv("ANTHROPIC_API_KEY"):
        print("找不到 ANTHROPIC_API_KEY，請先在 .env 填入。")
        return 2

    settings = get_settings()
    prompt = load_prompt("smoke/cache_probe")
    results = []
    for n in (1, 2):
        rp = prompt.render(n=n)
        result = complete(rp.system, rp.user, provider="anthropic", max_tokens=1024)
        results.append(result)
        print(
            f"[{n}] {result.model} effort={settings.anthropic_effort} stop={result.stop_reason} "
            f"in={result.input_tokens} out={result.output_tokens} "
            f"cache_write={result.cache_write_tokens} cache_read={result.cache_read_tokens}"
        )
        print(f"    {result.text.strip()}")

    if results[1].cache_read_tokens == 0:
        print("第二次呼叫沒有命中快取：檢查 system 前綴是否超過 512 tokens、是否有變動內容。")
        return 1
    print("prompt cache OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
