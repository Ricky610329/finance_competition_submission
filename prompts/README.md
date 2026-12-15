# prompts/

所有送給 LLM 的 prompt 模板都放在這裡，用 git 管版本。程式端用 `llm.load_prompt()` 載入：

```python
from llm import complete, load_prompt

rp = load_prompt("smoke/cache_probe").render(n=2)
result = complete(rp.system, rp.user)
rp.prompt_hash  # 渲染結果的 sha256，之後做決策快取、重播時當鍵
```

## 目錄與命名

```
prompts/
├─ shared/   共用段落（只有 .system.j2），由其他 prompt 的 system_prefix 引入
├─ smoke/    smoke test 用
└─ <模組>/   之後的 persona/、memory/、cognition/、decision/ 照同一套規則
```

一個 prompt 由兩個檔案組成，至少要有一個：

| 檔案 | 放什麼 |
|---|---|
| `<模組>/<名稱>.system.j2` | 固定、可快取的內容：背景、規則、人格敘事等 |
| `<模組>/<名稱>.user.j2` | 每次會變的內容：事件、近況、問題 |

## Front matter

每個檔案開頭都要有 YAML front matter：

```yaml
---
version: 1                                   # 必填，整數；內容有任何修改就加 1
description: 這個模板在做什麼
variables: [persona, event, memory]          # 模板用到的所有變數，和實際用到的不一致會報錯
system_prefix: [shared/simulator_background] # 選填，只能寫在 .system.j2
---
```

模板 id 由路徑決定（例如 `smoke/cache_probe.system`），不另外寫。

## 規則

- **改內容就加版本。** `versions` 和 `prompt_hash` 會記錄在每次渲染的結果裡，實驗結果才對得回是哪一版 prompt。
- **共用段落用 `system_prefix`，不要用 `{% include %}`。** 每一段會變成獨立的 system block，各自帶 cache breakpoint（最多 4 段）。共用背景因此能跨人格命中快取。
- **快取前綴不能變動。**
  - system 裡不放日期、時間戳、亂數，也不放順序不固定的清單。
  - 會變的內容一律放 user。
  - 前綴太短不會被快取：Haiku 5.5 要 ≥ 512 tokens，GPT-5.6 要 ≥ 1024 tokens。
- **消融開關放在 user，寫成 `{% if memory %}…{% endif %}`。**
  - 變數要宣告在 `variables`。
  - 關閉時傳 `memory=None`，不要省略；沒傳會報錯（StrictUndefined）。
- **數值要給參照點。** 例如「100 萬」要配上當事人的所得、資產，才知道是大是小。
- **換行一律 LF。** loader 會把 CRLF 轉成 LF，所以 Windows 和其他平台算出來的 hash 會一致。
