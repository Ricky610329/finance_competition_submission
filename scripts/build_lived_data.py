"""建立「生活經驗層」需要的台灣官方月資料：data/lived/。

設計見 docs/lived-experience.md。只用官方來源：主計總處、勞動部、中央銀行、證交所。

用法：
    uv run python scripts/build_lived_data.py fetch    # 下載原始檔到 data/raw/lived/（不進 git，已存在就略過）
    uv run python scripts/build_lived_data.py build    # 解析原始檔 → data/lived/*.csv、sources.yaml
    uv run python scripts/build_lived_data.py all      # 兩步都做

注意：
- 不呼叫任何 LLM API。
- 下載檔視為不受信任的資料：只用標準函式庫的 zipfile / xml / json 與 pdfplumber 解析，不執行其中任何內容。
- 薪情平臺（earnings.dgbas.gov.tw）的查詢結果要在瀏覽器送出表單後按「下載 ODS」，
  腳本無法代勞；兩個 ODS 放在 data/raw/lived/earnings/，查詢條件寫在 README。
- 請求一律用 curl 預設的 User-Agent，不偽裝成瀏覽器；有的站台（stat.gov.tw）會擋 Python urllib 的預設 UA。
"""
from __future__ import annotations

import csv
import datetime as dt
import json
import re
import subprocess
import sys
import time
import urllib.parse
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "lived"
OUT = ROOT / "data" / "lived"
FETCHED = "2026-11-08"  # 擷取日期（本次收集）

START = (2019, 12)
END = (2026, 10)


def month_range(start=START, end=END):
    y, m = start
    while (y, m) <= end:
        yield y, m
        m += 1
        if m > 12:
            y, m = y + 1, 1


def ym(y, m):
    return f"{y:04d}-{m:02d}"


def roc_to_date(s: str) -> dt.date:
    """'115-11-05' → date(2026,11,5)"""
    y, m, d = (int(x) for x in s.split("-"))
    return dt.date(y + 1911, m, d)


def add_months(y, m, k):
    t = y * 12 + (m - 1) + k
    return t // 12, t % 12 + 1


# ───────────────────────── 下載工具 ─────────────────────────

def curl(url: str, out: Path, *, retries=3, sleep=1.0) -> bool:
    out.parent.mkdir(parents=True, exist_ok=True)
    for i in range(retries):
        r = subprocess.run(["curl", "-sS", "-m", "120", "-L", "-f", "-o", str(out), url],
                           capture_output=True, text=True)
        if r.returncode == 0 and out.exists() and out.stat().st_size > 0:
            time.sleep(sleep)
            return True
        time.sleep(2 * (i + 1))
    print("  下載失敗：", url, file=sys.stderr)
    return False


def curl_text(url: str) -> str:
    r = subprocess.run(["curl", "-sS", "-m", "120", "-L", "-f", url], capture_output=True)
    return r.stdout.decode("utf-8", "replace")


# ───────────────────────── 解析工具 ─────────────────────────

NS_TABLE = "urn:oasis:names:tc:opendocument:xmlns:table:1.0"
NS_TEXT = "urn:oasis:names:tc:opendocument:xmlns:text:1.0"


def ods_rows(path: Path) -> list[list[str]]:
    """讀 ODS 第一張表，回傳文字格的列。只用標準函式庫，檔案大小設上限。"""
    z = zipfile.ZipFile(path)
    info = z.getinfo("content.xml")
    if info.file_size > 50_000_000:
        raise ValueError("content.xml 過大，拒絕解析：" + str(path))
    root = ET.fromstring(z.read("content.xml"))
    rows = []
    for tr in root.iter(f"{{{NS_TABLE}}}table-row"):
        r = []
        for c in tr:
            if c.tag not in (f"{{{NS_TABLE}}}table-cell", f"{{{NS_TABLE}}}covered-table-cell"):
                continue
            rep = int(c.get(f"{{{NS_TABLE}}}number-columns-repeated", "1"))
            txt = "".join("".join(p.itertext()) for p in c.findall(f"{{{NS_TEXT}}}p"))
            r += [txt] * (1 if rep > 50 else rep)
        if any(x.strip() for x in r):
            rows.append(r)
    return rows


def sdmx_load(path: Path):
    """讀 nstatdb 的 SDMX-JSON，回傳 {(序列代碼...): {'YYYY-MM': 值}}。值為 0 代表尚未公布，不收。"""
    d = json.loads(path.read_text(encoding="utf-8"))
    st = d["data"]["structure"]
    tv = [v["id"] for v in st["dimensions"]["observation"][0]["values"]]
    dims = st["dimensions"]["series"]
    out = {}
    for skey, s in d["data"]["dataSets"][0]["series"].items():
        idx = [int(x) for x in skey.split(":")]
        labels = tuple(dims[i]["values"][j]["id"] for i, j in enumerate(idx))
        ser = {}
        for pos, val in s["observations"].items():
            t = tv[int(pos)]
            m = re.fullmatch(r"(\d{4})-M(\d{1,2})", t)
            if not m or val[0] in (0, None):
                continue
            ser[ym(int(m.group(1)), int(m.group(2)))] = val[0]
        out[labels] = ser
    names = {tuple(): st["name"]}
    return out, st


def parse_news_rows(html: str):
    """stat.gov.tw 新聞稿列表：回傳 [(發布日期 date, 標題, 連結)]。逐列解析，避免標題與日期錯位。"""
    res = []
    for r in re.findall(r"<tr>(.*?)</tr>", html, flags=re.S):
        a = re.search(r'href="(News_Content\.aspx[^"]+)"[^>]*title="([^"]+)"', r)
        d = re.search(r"<span>(\d{3}-\d\d-\d\d)</span>", r)
        if a and d:
            res.append((roc_to_date(d.group(1)), a.group(2).replace("&amp;", "&"), a.group(1).replace("&amp;", "&")))
    return res


# ───────────────────────── 設定：series 與行業對照 ─────────────────────────

CPI_ITEMS = {  # series → (SDMX fldid, 中文名)
    "cpi_all_yoy": ("1", "總指數"),
    "cpi_food_yoy": ("2", "一.食物類"),
    "cpi_vegetable_yoy": ("13", "7.蔬菜"),
    "cpi_dining_out_yoy": ("27", "17.外食費"),
    "cpi_fuel_yoy": ("56", "2.油料費"),
    "cpi_rent_yoy": ("37", "1.房租"),
}

# 薪情平臺欄位名（已把 ﹑ 換成 、）→ 英文 snake_case
INDUSTRY_EARN = {
    "工業及服務業": "all_industries",
    "工業": "industry_sector",
    "礦業及土石採取業": "mining",
    "製造業": "manufacturing",
    "電子零組件製造業": "electronic_parts",
    "電腦、電子產品及光學製品製造業": "computer_electronics_optical",
    "電力及燃氣供應業": "electricity_gas",
    "用水供應及污染整治業": "water_waste",
    "營建工程業": "construction",
    "服務業": "services_sector",
    "批發及零售業": "wholesale_retail",
    "運輸及倉儲業": "transport_storage",
    "住宿及餐飲業": "accommodation_food",
    "出版影音及資通訊業": "information_communication",
    "金融及保險業": "finance_insurance",
    "不動產業": "real_estate",
    "專業、科學及技術服務業": "professional_scientific_tech",
    "支援服務業": "support_services",
    "教育業（不含小學以上各級公私立學校等）": "education",
    "醫療保健及社會工作服務業": "health_social_work",
    "藝術、娛樂及休閒服務業": "arts_recreation",
    "其他服務業": "other_services",
}
# 薪情平臺 sIND_CODE（查詢表單的行業代碼）
EARN_CODES = {"all_industries": "1", "industry_sector": "2", "services_sector": "3", "mining": "10",
              "manufacturing": "20", "electronic_parts": "2600", "computer_electronics_optical": "2700",
              "electricity_gas": "30", "water_waste": "40", "construction": "50", "wholesale_retail": "60",
              "transport_storage": "70", "accommodation_food": "80", "information_communication": "90",
              "finance_insurance": "100", "real_estate": "110", "professional_scientific_tech": "120",
              "support_services": "130", "education": "140", "health_social_work": "150",
              "arts_recreation": "160", "other_services": "170"}

# 勞動部減班休息 PDF 的行業列 → 英文（關鍵字比對，公告用字隨年份略有不同）
FURLOUGH_KEYS = [
    ("總計", "total"),
    ("農、林、漁、牧業", "agriculture"),
    ("礦業及土石採取業", "mining"),
    ("金屬機電工業", "manufacturing_metal_machinery"),
    ("資訊電子工業", "manufacturing_it_electronics"),
    ("化學工業", "manufacturing_chemical"),
    ("民生工業", "manufacturing_consumer"),
    ("製造業", "manufacturing"),
    ("電力及燃氣供應業", "electricity_gas"),
    ("用水供應及污染整治業", "water_waste"),
    ("營建工程業", "construction"),
    ("營造工程業", "construction"),
    ("批發及零售業", "wholesale_retail"),
    ("運輸及倉儲業", "transport_storage"),
    ("住宿及餐飲業", "accommodation_food"),
    ("出版", "information_communication"),
    ("金融及保險業", "finance_insurance"),
    ("不動產業", "real_estate"),
    ("專業、科學及技術服務業", "professional_scientific_tech"),
    ("支援服務業", "support_services"),
    ("公共行政", "public_admin"),
    ("教育業", "education"),
    ("醫療保健", "health_social_work"),
    ("藝術、娛樂及休閒服務業", "arts_recreation"),
    ("其他服務業", "other_services"),
]
FURLOUGH_ORDER = ["total", "agriculture", "mining", "manufacturing", "manufacturing_metal_machinery",
                  "manufacturing_it_electronics", "manufacturing_chemical", "manufacturing_consumer",
                  "electricity_gas", "water_waste", "construction", "wholesale_retail", "transport_storage",
                  "accommodation_food", "information_communication", "finance_insurance", "real_estate",
                  "professional_scientific_tech", "support_services", "public_admin", "education",
                  "health_social_work", "arts_recreation", "other_services"]
FURLOUGH_SUBS = {"manufacturing_metal_machinery", "manufacturing_it_electronics",
                 "manufacturing_chemical", "manufacturing_consumer"}

# ───────────────────────── fetch ─────────────────────────

def fetch_twse():
    d = RAW / "twse"
    for y, m in month_range():
        out = d / f"FMTQIK_{y}{m:02d}.json"
        if out.exists() and out.stat().st_size > 200:
            continue
        curl(f"https://www.twse.com.tw/rwd/zh/afterTrading/FMTQIK?date={y}{m:02d}01&response=json", out, sleep=2.5)
    # 另一個證交所端點，當作核對用（發行量加權股價指數歷史資料）
    for y, m in [(2019, 12), (2020, 3), (2021, 7), (2023, 1), (2024, 8), (2025, 4), (2026, 9)]:
        out = d / f"MI_5MINS_HIST_{y}{m:02d}.json"
        if not out.exists():
            curl(f"https://www.twse.com.tw/rwd/zh/TAIEX/MI_5MINS_HIST?date={y}{m:02d}01&response=json", out, sleep=2.5)


def sdmx_url(fid, key, start, end):
    return f"https://nstatdb.dgbas.gov.tw/dgbasall/webMain.aspx?sdmx/{fid}/{key}&startTime={start}&endTime={end}"


def fetch_sdmx():
    d = RAW / "dgbas_sdmx"
    items = "+".join(v[0] for v in CPI_ITEMS.values())
    jobs = {
        "A030101015_cpi.json": ("A030101015", f"{items}...M.", "2018-M12", "2026-M10"),
        "A040107010_unemployment.json": ("A040107010", "12.1..M.", "2019-M12", "2026-M10"),
        "A093004020_mortgage_mirror.json": ("A093004020", "2.2..M.", "2019-M12", "2026-M10"),
        "A046301010_regular_wage.json": ("A046301010", "+".join(str(i) for i in range(1, 47)) + ".1..M.", "2018-M12", "2026-M10"),
        "A041205010_furlough_mirror.json": ("A041205010", "1+2+3+4+5+6...M.", "2020-M1", "2026-M10"),
    }
    for fn, (fid, key, s, e) in jobs.items():
        out = d / fn
        if not out.exists():
            curl(sdmx_url(fid, key, s, e), out)


NEWS_LISTS = {"cpi": 2668, "unemployment": 2706, "wage": 2724}


def fetch_release_lists():
    d = RAW / "release_lists"
    for k, n in NEWS_LISTS.items():
        out = d / f"{k}_news.html"
        if not out.exists():
            curl(f"https://www.stat.gov.tw/News.aspx?n={n}&sms=10980&page=1&PageSize=200", out)


MOL_PAGE = "https://www.mol.gov.tw/1607/28162/28166/28218/28228/30525/post"


def mol_pdf_list():
    """回傳 [(發布日 date, 連結)]，由 raw 的公告頁解析。"""
    html = (RAW / "mol" / "furlough_page.html").read_text(encoding="utf-8", errors="replace")
    res = {}
    for href in re.findall(r'href="(/media/[^"]+\.pdf\?mediaDL=true)"', html):
        name = urllib.parse.unquote(href)
        m = re.search(r"(\d{2,3})年(\d{1,2})月(\d{1,2})日公[布告]勞雇雙方協商減少工時統計", name)
        if m:
            date = dt.date(int(m.group(1)) + 1911, int(m.group(2)), int(m.group(3)))
            res[date] = href
    return dict(sorted(res.items()))


def furlough_picks():
    """每個月取公布日最後一次。回傳 {YYYY-MM: (date, href)}。"""
    picks = {}
    for date, href in mol_pdf_list().items():
        picks[ym(date.year, date.month)] = (date, href)  # 依日期遞增，後者覆蓋前者
    return picks


def fetch_mol():
    d = RAW / "mol"
    page = d / "furlough_page.html"
    if not page.exists():
        curl(MOL_PAGE, page)
    (d / "pdf").mkdir(exist_ok=True)
    for month, (date, href) in furlough_picks().items():
        if not (START <= (int(month[:4]), int(month[5:])) <= END):
            continue
        out = d / "pdf" / f"{date.isoformat()}.pdf"
        if out.exists() and out.stat().st_size > 1000:
            continue
        url = "https://www.mol.gov.tw" + urllib.parse.quote(href, safe="/?=&")
        curl(url, out, sleep=0.7)


def fetch_cbc():
    d = RAW / "cbc"
    page = d / "cp528.html"
    if not page.exists():
        curl("https://www.cbc.gov.tw/tw/cp-528-1079-B4682-1.html", page)
    html = page.read_text(encoding="utf-8", errors="replace")
    for ext in ("ods", "pdf"):
        out = d / f"5newloan.{ext}"
        if out.exists():
            continue
        m = re.search(r'<a href="(https://www\.cbc\.gov\.tw/tw/dl-[^"]+)" title="5newloan\.' + ext + '"', html)
        if m:
            curl(m.group(1), out)


CPI_PR_MONTHS = [(2020, 6), (2021, 12), (2022, 9), (2023, 6), (2024, 3), (2025, 9), (2026, 9), (2026, 10)]  # 抽查月份（逐月核對另做）
WAGE_PR_MONTHS = [(2026, 7)]


def news_link_for(kind, y, m):
    html = (RAW / "release_lists" / f"{kind}_news.html").read_text(encoding="utf-8", errors="replace")
    pat = {"cpi": rf"^{y-1911}年{m}月消費者物價指數", "wage": rf"^{y-1911}年{m}月底?工業及服務業"}[kind]
    for date, title, href in parse_news_rows(html):
        if re.match(pat, title):
            return date, href
    return None, None


def fetch_press_release_tables():
    """物價與薪資新聞稿附的統計表（ODS），核對用。"""
    for y, m in [(y, m) for y, m in month_range()]:
        out = RAW / "cpi_pr" / f"t{y-1911}{m:02d}_1.ods"
        if out.exists():
            continue
        date, href = news_link_for("cpi", y, m)
        if not href:
            continue
        page = RAW / "cpi_pr" / f"news_{y-1911}{m:02d}.html"
        curl("https://www.stat.gov.tw/" + href, page, sleep=0.5)
        links = re.findall(r'href="(https://ws\.dgbas\.gov\.tw/[^"]+_1\.ods)"', page.read_text(encoding="utf-8", errors="replace"))
        if links:
            curl(links[0], out)
    for y, m in WAGE_PR_MONTHS:
        out = RAW / "wage_pr" / f"{y-1911}{m:02d}_table8.ods"
        if out.exists():
            continue
        date, href = news_link_for("wage", y, m)
        if not href:
            continue
        page = RAW / "wage_pr" / f"news_{y-1911}{m:02d}.html"
        curl("https://www.stat.gov.tw/" + href, page, sleep=0.5)
        txt = page.read_text(encoding="utf-8", errors="replace")
        base = re.search(r'(https://ws\.dgbas\.gov\.tw/001/Upload/463/relfile/10980/\d+/)', txt)
        if base:
            curl(base.group(1) + urllib.parse.quote("表8.ods"), out)


def do_fetch():
    fetch_twse()
    fetch_sdmx()
    fetch_release_lists()
    fetch_mol()
    fetch_cbc()
    fetch_press_release_tables()


# ───────────────────────── build ─────────────────────────

class Collector:
    def __init__(self):
        self.rows = []  # (series, month, value, unit, released)
        self.meta = {}

    def add(self, series, month, value, unit, released):
        self.rows.append((series, month, value, unit, released.isoformat()))


def fmt(v):
    if isinstance(v, float):
        s = f"{v:.4f}".rstrip("0").rstrip(".")
        return s if s not in ("-0", "") else "0"
    return str(v)


# ---- CPI 與新聞稿發布日 ----

def cpi_release_map():
    html = (RAW / "release_lists" / "cpi_news.html").read_text(encoding="utf-8", errors="replace")
    res = {}
    for date, title, href in parse_news_rows(html):
        m = re.match(r"(\d{2,3})年(\d{1,2})月消費者物價指數\(CPI\)年增率(漲|跌|持平)?([\d.]+)?", title)
        if m:
            y, mo = int(m.group(1)) + 1911, int(m.group(2))
            v = float(m.group(4) or 0) * (-1 if m.group(3) == "跌" else 1)
            res[ym(y, mo)] = (date, v)
    return res


def unemp_release_map():
    html = (RAW / "release_lists" / "unemployment_news.html").read_text(encoding="utf-8", errors="replace")
    res = {}
    for date, title, href in parse_news_rows(html):
        m = re.match(r"(\d{2,3})年(\d{1,2})月就業人數(?:為)?.*?失業率(?:為)?([\d.]+)%", title)
        if m:
            res[ym(int(m.group(1)) + 1911, int(m.group(2)))] = (date, float(m.group(3)))
    return res


def wage_release_map():
    html = (RAW / "release_lists" / "wage_news.html").read_text(encoding="utf-8", errors="replace")
    res, inferred = {}, set()
    for date, title, href in parse_news_rows(html):
        m = re.match(r"(\d{2,3})年(\d{1,2})月", title)
        if m and "全年" not in title:
            res[ym(int(m.group(1)) + 1911, int(m.group(2)))] = date
            continue
        m = re.match(r"(\d{2,3})年全年", title)
        if m:  # 12 月資料與全年統計一併發布，用全年新聞稿日期
            k = ym(int(m.group(1)) + 1911, 12)
            res[k] = date
            inferred.add(k)
    return res, inferred


CPI_LABELS = {"cpi_all_yoy": "總指數", "cpi_food_yoy": "食物類", "cpi_vegetable_yoy": "蔬菜",
              "cpi_dining_out_yoy": "外食費", "cpi_fuel_yoy": "油料費", "cpi_rent_yoy": "房租"}


def cpi_official_yoy(y, m):
    """主計總處新聞稿表 1（消費者物價指數變動分析表）的「與上年同月比較」(%)。回傳 {series: 值}。"""
    f = RAW / "cpi_pr" / f"t{y-1911}{m:02d}_1.ods"
    R = ods_rows(f)
    out = {}
    for s, lab in CPI_LABELS.items():
        for r in R:
            cells = [c.strip() for c in r]
            hit = [i for i, c in enumerate(cells) if re.sub(r"^[一二三四五六七]+[、.．]", "", re.sub(r"[\s　]", "", c)) == lab]
            if hit:
                try:
                    out[s] = float(cells[hit[0] + 5].replace(",", ""))
                except (ValueError, IndexError):
                    continue
                break
    missing = [s for s in CPI_LABELS if s not in out]
    if missing:
        raise KeyError(f"{f.name} 找不到 {missing}")
    return out


def build_cpi(col: Collector):
    """年增率直接取主計總處新聞稿表 1 的官方值（官方由未四捨五入的指數計算）。
    另外保留由總體統計資料庫的指數（兩位小數）自算的年增率，只用來核對。"""
    data, st = sdmx_load(RAW / "dgbas_sdmx" / "A030101015_cpi.json")
    rel = cpi_release_map()
    computed = {}
    for series, (fid, name) in CPI_ITEMS.items():
        idx = data[(fid,)]
        for y, m in month_range():
            py, pm = add_months(y, m, -12)
            a, b = idx.get(ym(y, m)), idx.get(ym(py, pm))
            if a is not None and b is not None:
                computed[(series, ym(y, m))] = round((a / b - 1) * 100, 2)
    for y, m in month_range():
        off = cpi_official_yoy(y, m)
        for series in CPI_ITEMS:
            col.add(series, ym(y, m), off[series], "%", rel[ym(y, m)][0])
    return computed, rel


def build_unemployment(col: Collector):
    data, st = sdmx_load(RAW / "dgbas_sdmx" / "A040107010_unemployment.json")
    ser = data[("12", "1")]
    rel = unemp_release_map()
    for y, m in month_range():
        k = ym(y, m)
        if k in ser:
            col.add("unemployment_rate", k, ser[k], "%", rel[k][0])
    return ser, rel


def parse_earnings_ods(path: Path):
    """薪情平臺匯出表 → {(item, industry_key, prop): {YYYY-MM: float}}。"""
    R = ods_rows(path)
    head_ind, head_prop = R[0], R[2]
    cols = {}
    cur = ""
    for c in range(2, len(head_ind)):
        if head_ind[c].strip():
            cur = head_ind[c].strip().replace("﹑", "、")
        cols[c] = (cur, head_prop[c].strip() if c < len(head_prop) else "")
    out = {}
    item = ""
    for r in R[3:]:
        if r[0].startswith("註"):
            break
        if r[0].strip():
            item = r[0].strip()
        mm = re.fullmatch(r"(\d{2,3})年(\d{1,2})月", r[1].strip())
        if not mm:
            continue
        k = ym(int(mm.group(1)) + 1911, int(mm.group(2)))
        for c, (ind, prop) in cols.items():
            if c >= len(r):
                continue
            s = r[c].strip().replace(",", "")
            try:
                v = float(s)
            except ValueError:
                continue  # '-' 等不可比較或無資料
            key = INDUSTRY_EARN.get(ind)
            if key is None:
                raise KeyError("未對照的行業欄名：" + ind)
            out.setdefault((item, key, prop), {})[k] = v
    return out


def build_earnings(col: Collector):
    ot = parse_earnings_ods(RAW / "earnings" / "overtime_B06_V.ods")
    wg = parse_earnings_ods(RAW / "earnings" / "wage_A02_V_RRV.ods")
    rel, inferred = wage_release_map()
    for (item, key, prop), ser in ot.items():
        assert item.startswith("加班工時") and prop == "統計值", (item, prop)
        for k, v in ser.items():
            if START <= (int(k[:4]), int(k[5:])) <= END:
                col.add(f"overtime_hours_{key}", k, v, "hours_per_person_month", rel[k])
    for (item, key, prop), ser in wg.items():
        if not prop.startswith("較上年同期增減率"):
            continue
        assert item.startswith("每人每月經常性薪資"), item
        for k, v in ser.items():
            col.add(f"regular_wage_yoy_{key}", k, v, "%", rel[k])
    return ot, wg, rel, inferred


# ---- 勞動部減班休息 ----

def furlough_parse_pdf(path: Path):
    """回傳 ({行業key: (家數, 人數)}, 首頁文字)。用字元位置把折行的行業名與數字配對。"""
    import pdfplumber
    with pdfplumber.open(path) as pdf:
        page = pdf.pages[0].dedupe_chars()  # 少數 PDF 的字被重疊畫兩次（如 2020-05-25 的住宿及餐飲業）
        text = page.extract_text() or ""
        words = page.extract_words()
    # 「按地區分」標題之前才是按行業分
    cut = min((w["top"] for w in words if w["text"].startswith("勞雇雙方協商減少工時-按地區")), default=10_000)
    # 標題是一整個字，若被拆開就用「地區別」
    cut = min([cut] + [w["top"] - 30 for w in words if w["text"] == "地區別"])
    head_top = min((w["top"] for w in words if w["text"] == "行業別"), default=100)
    body = [w for w in words if head_top + 6 < w["top"] < cut]
    names = [w for w in body if w["x0"] < 300]
    nums = [w for w in body if w["x0"] >= 330]
    # 數字依 top 分群成列（家數、人數同一列）
    nums.sort(key=lambda w: w["top"])
    rowsn = []
    for w in nums:
        if rowsn and abs(w["top"] - rowsn[-1][0]["top"]) < 4:
            rowsn[-1].append(w)
        else:
            rowsn.append([w])
    rows = []
    for r in rowsn:
        r.sort(key=lambda w: w["x0"])
        if len(r) != 2:
            raise ValueError(f"{path.name}: 數字列不是兩欄 {[w['text'] for w in r]}")
        rows.append({"top": sum(w["top"] for w in r) / 2, "nums": [w["text"] for w in r], "name": []})
    for w in names:
        if w["text"] in ("行業別",):
            continue
        j = min(range(len(rows)), key=lambda i: abs(rows[i]["top"] - w["top"]))
        rows[j]["name"].append((w["top"], w["text"]))
    res = {}
    # 公告的行業列順序固定（共 24 列）。折行的行業名偶爾會和下一列的名稱疊在同一個位置（如 2020-07-24），
    # 這時用順序決定列的歸屬，並檢查所有名稱文字裡含有每個行業的關鍵字。
    by_order = None
    if len(rows) == len(FURLOUGH_ORDER):
        alltext = "".join(w["text"] for w in sorted(names, key=lambda w: (round(w["top"]), w["x0"])))
        alltext = alltext.replace("行業別", "")
        kw = {"total": "總計", "agriculture": "農、林", "mining": "礦業", "manufacturing": "製造業",
              "manufacturing_metal_machinery": "金屬機電", "manufacturing_it_electronics": "資訊電子",
              "manufacturing_chemical": "化學工業", "manufacturing_consumer": "民生工業", "electricity_gas": "電力及燃氣",
              "water_waste": "用水供應", "construction": "工程業", "wholesale_retail": "批發", "transport_storage": "運輸",
              "accommodation_food": "住宿", "information_communication": "出版", "finance_insurance": "金融",
              "real_estate": "不動產", "professional_scientific_tech": "專業", "support_services": "支援服務",
              "public_admin": "公共行政", "education": "教育", "health_social_work": "醫療保健",
              "arts_recreation": "藝術", "other_services": "其他服務"}
        if all(kw[k] in alltext for k in FURLOUGH_ORDER):
            by_order = FURLOUGH_ORDER
    for ri, r in enumerate(rows):
        name = "".join(t for _, t in sorted(r["name"]))
        if by_order:
            key = by_order[ri]
            def num(s):
                return 0 if s.strip() == "-" else int(s.replace(",", ""))
            res[key] = (num(r["nums"][0]), num(r["nums"][1]))
            continue
        key = next((v for k, v in FURLOUGH_KEYS if name.startswith(k) or (k == "出版" and "資通訊" in name) or (k == "醫療保健" and name.startswith("醫療保健"))), None)
        if key is None:
            raise KeyError(f"{path.name}: 未對照的行業 {name!r}")
        def num(s):
            return 0 if s.strip() == "-" else int(s.replace(",", ""))
        res[key] = (num(r["nums"][0]), num(r["nums"][1]))
    return res, text


def build_furlough(col: Collector):
    picks = furlough_picks()
    parsed = {}
    for month, (date, href) in picks.items():
        y, m = int(month[:4]), int(month[5:])
        if not (START <= (y, m) <= END):
            continue
        data, text = furlough_parse_pdf(RAW / "mol" / "pdf" / f"{date.isoformat()}.pdf")
        parsed[month] = (date, data, text)
        for key, (firms, persons) in data.items():
            if key == "total":
                col.add("furlough_persons", month, persons, "persons", date)
                col.add("furlough_firms", month, firms, "firms", date)
            else:
                col.add(f"furlough_persons_{key}", month, persons, "persons", date)
    return parsed


# ---- 央行 ----

def cbc_release(y, m):
    """央行新承做放款統計多在次月 18 至 23 日公布（查得 2022-07-22、2025-09-18、2026-07-22）。
    推算用次月 25 日，偏保守，避免用到公布前的資料。"""
    ny, nm = add_months(y, m, 1)
    return dt.date(ny, nm, 25)


def build_mortgage(col: Collector):
    R = ods_rows(RAW / "cbc" / "5newloan.ods")
    assert R[2][1].strip() == "購屋貸款" and R[3][1].strip() == "金額" and R[3][2].strip() == "利率", R[2:4]
    ser = {}
    for r in R[4:]:
        mm = re.fullmatch(r"(\d{2,3})/(\d{1,2})", r[0].strip())
        if mm:
            ser[ym(int(mm.group(1)) + 1911, int(mm.group(2)))] = float(r[2].replace(",", ""))
    for y, m in month_range():
        k = ym(y, m)
        if k in ser:
            col.add("mortgage_rate_new", k, ser[k], "%", cbc_release(y, m))
    return ser


# ---- 證交所 ----

def build_taiex():
    rows = {}
    for p in sorted((RAW / "twse").glob("FMTQIK_*.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        assert d["stat"] == "OK", p
        i = d["fields"].index("發行量加權股價指數")
        for r in d["data"]:
            y, m, dd = (int(x) for x in r[0].split("/"))
            date = dt.date(y + 1911, m, dd)
            rows[date] = float(r[i].replace(",", ""))
    lo, hi = dt.date(2019, 12, 1), dt.date(2026, 10, 31)
    return {k: v for k, v in sorted(rows.items()) if lo <= k <= hi}


# ───────────────────────── 核對 ─────────────────────────

def check_cpi(col: Collector, computed, rel):
    """① 總指數年增率與新聞稿標題逐月比；② 各分項與「由指數自算」的年增率比（自算只有兩位小數指數，預期差 0.0x）；
    ③ 另列抽查月份的表 1 原值。"""
    mine = {(s, m): v for s, m, v, u, r in col.rows if s in CPI_ITEMS}
    mism = [f"{m}: csv {mine[('cpi_all_yoy', m)]} vs 新聞稿標題 {rel[m][1]}" for (s, m) in mine
            if s == "cpi_all_yoy" and abs(mine[(s, m)] - rel[m][1]) > 0.0051]
    n_all = sum(1 for (s, m) in mine if s == "cpi_all_yoy")
    per = {}
    for (s, m), v in mine.items():
        c = computed.get((s, m))
        if c is None:
            continue
        e = per.setdefault(s, {"n": 0, "max_abs": 0.0, "n_gt_0.05": 0, "n_gt_0.10": 0})
        d = abs(c - v)
        e["n"] += 1
        e["max_abs"] = round(max(e["max_abs"], d), 3)
        e["n_gt_0.05"] += d > 0.0501
        e["n_gt_0.10"] += d > 0.1001
    spot = []
    for y, m in CPI_PR_MONTHS:
        f = RAW / "cpi_pr" / f"t{y-1911}{m:02d}_1.ods"
        if f.exists():
            off = cpi_official_yoy(y, m)  # 同一份檔重新解析
            for s in CPI_ITEMS:
                spot.append({"月份": ym(y, m), "series": s, "csv": mine[(s, ym(y, m))], "新聞稿表1": off[s],
                             "一致": mine[(s, ym(y, m))] == off[s], "檔案": f.name})
    return {
        "總指數_vs_新聞稿標題": {"對照": "主計總處新聞稿標題（News.aspx?n=2668）的 CPI 年增率", "月數": n_all, "差異": mism},
        "csv_vs_由指數自算": per,
        "抽查_表1原值": spot,
    }


def check_unemployment(col, rel):
    n, mism = 0, []
    for s, m, v, u, r in col.rows:
        if s == "unemployment_rate":
            n += 1
            if abs(v - rel[m][1]) > 0.0051:
                mism.append(f"{m}: csv {v} vs 新聞稿標題 {rel[m][1]}")
    return {"對照": "主計總處新聞稿標題（News.aspx?n=2706）的失業率", "月數": n, "差異": mism}


def check_earnings(col, ot, wg):
    ver = {}
    # ① 製造業加班工時 vs 薪資新聞稿表 8（115 年 1~7 月）
    f = RAW / "wage_pr" / "115" "07_table8.ods"
    chk = []
    if f.exists():
        R = ods_rows(f)
        start = next(i for i, r in enumerate(R) if r[0].startswith("115年1至"))
        mine = {(s, m): v for s, m, v, u, r in col.rows}
        for j in range(1, 8):
            lab, vals = R[start + j][0].strip(), R[start + j]
            assert lab.startswith(f"{j}月"), lab
            orig = float(vals[5])
            mv = mine.get(("overtime_hours_manufacturing", ym(2026, j)))
            chk.append({"月份": ym(2026, j), "csv": mv, "官方新聞稿表8": orig, "一致": mv == orig})
    ver["overtime_manufacturing_vs_press_table8"] = chk
    # ② 經常性薪資年增率 vs 由總體統計資料庫的薪資水準自行計算
    lv, st = sdmx_load(RAW / "dgbas_sdmx" / "A046301010_regular_wage.json")
    # fldid 順序與行業名對照
    names = {v["id"]: v["name"] for v in st["dimensions"]["series"][0]["values"]}
    sdmx_name = {  # 總體統計資料庫的行業名 → key（只比對有對照的）
        "工業及服務業": "all_industries", "工業部門": "industry_sector", "礦業及土石採取業": "mining",
        "製造業": "manufacturing", "電子零組件製造業": "electronic_parts",
        "電腦、電子產品及光學製品製造業": "computer_electronics_optical", "電力及燃氣供應業": "electricity_gas",
        "用水供應及污染整治業": "water_waste", "營建工程業": "construction", "服務業部門": "services_sector",
        "批發及零售業": "wholesale_retail", "運輸及倉儲業": "transport_storage", "住宿及餐飲業": "accommodation_food",
        "出版、影音製作、傳播及資通訊服務業": "information_communication", "金融及保險業": "finance_insurance",
        "不動產業": "real_estate", "專業、科學及技術服務業": "professional_scientific_tech",
        "支援服務業": "support_services", "教育業（不含各級公私立學校等）": "education",
        "醫療保健及社會工作服務業": "health_social_work", "藝術、娛樂及休閒服務業": "arts_recreation",
        "其他服務業": "other_services"}
    key_by_id = {i: sdmx_name[n] for i, n in names.items() if n in sdmx_name}
    mine = {(s, m): v for s, m, v, u, r in col.rows}
    n = 0
    worst = (0, None)
    bad = []
    for (fid, sx), ser in lv.items():
        key = key_by_id.get(fid)
        if key is None:
            continue
        for y, m in month_range():
            k = ym(y, m)
            py, pm = add_months(y, m, -12)
            a, b = ser.get(k), ser.get(ym(py, pm))
            o = mine.get((f"regular_wage_yoy_{key}", k))
            if a and b and o is not None:
                n += 1
                d = abs(round((a / b - 1) * 100, 2) - o)
                if d > worst[0]:
                    worst = (d, f"{key} {k}")
                if d > 0.0151:
                    bad.append(f"{key} {k}: 自算 {round((a/b-1)*100,2)} vs 薪情平臺 {o}")
    ver["regular_wage_yoy_vs_dgbas_levels"] = {
        "對照": "總體統計資料庫 A046301010（每人每月經常性薪資水準）自算年增率 vs 薪情平臺的官方年增率",
        "比對筆數": n, "最大差異(百分點)": round(worst[0], 3), "最大差異位置": worst[1], "差異超過0.015": bad[:20], "超標筆數": len(bad)}
    return ver


def check_furlough(col, parsed):
    bad = []
    for m, (date, data, text) in parsed.items():
        tot = data["total"]
        top = {k: v for k, v in data.items() if k != "total" and k not in FURLOUGH_SUBS}
        s0, s1 = sum(v[0] for v in top.values()), sum(v[1] for v in top.values())
        if (s0, s1) != tuple(tot):
            bad.append(f"{m}: 各行業加總 {s0}/{s1} ≠ 總計 {tot[0]}/{tot[1]}")
        sub = sum(data.get(k, (0, 0))[1] for k in FURLOUGH_SUBS)
        if sub != data.get("manufacturing", (0, 0))[1]:
            bad.append(f"{m}: 製造業細項加總 {sub} ≠ 製造業 {data.get('manufacturing')}")
        mt = re.search(r"總計\s+([\d,]+|-)\s+([\d,]+|-)", text)
        if not mt or (int(mt.group(1).replace(",", "")), int(mt.group(2).replace(",", ""))) != tuple(tot):
            bad.append(f"{m}: 首頁文字的總計與位置解析不同")
    # 獨立的文字比對：不看座標，只用首頁文字裡「行業名 家數 人數」同一行的列（折行的行業名略過）
    names_txt = {"agriculture": ["農、林、漁、牧業"], "mining": ["礦業及土石採取業"], "manufacturing": ["製造業"],
                 "manufacturing_metal_machinery": ["金屬機電工業"], "manufacturing_it_electronics": ["資訊電子工業"],
                 "manufacturing_chemical": ["化學工業"], "manufacturing_consumer": ["民生工業"],
                 "electricity_gas": ["電力及燃氣供應業"], "water_waste": ["用水供應及污染整治業"],
                 "construction": ["營建工程業", "營造工程業"], "wholesale_retail": ["批發及零售業"],
                 "transport_storage": ["運輸及倉儲業"], "accommodation_food": ["住宿及餐飲業"],
                 "information_communication": ["出版影音及資通訊業"], "finance_insurance": ["金融及保險業"],
                 "real_estate": ["不動產業"], "professional_scientific_tech": ["專業、科學及技術服務業"],
                 "support_services": ["支援服務業"], "education": ["教育業"],
                 "health_social_work": ["醫療保健及社會工作服務業"], "arts_recreation": ["藝術、娛樂及休閒服務業"],
                 "other_services": ["其他服務業"]}
    tc = {}
    for m, (date, data, text) in parsed.items():
        lines = [l.strip() for l in text.split("\n")]
        for key, variants in names_txt.items():
            for v in variants:
                hit = [re.fullmatch(re.escape(v) + r"\s+(\d[\d,]*|-)\s+(\d[\d,]*|-)", l) for l in lines]
                hit = [h for h in hit if h]
                if hit:
                    f1, p1 = (0 if x == "-" else int(x.replace(",", "")) for x in hit[0].groups())
                    e = tc.setdefault(key, {"比對月數": 0, "不一致": []})
                    e["比對月數"] += 1
                    if (f1, p1) != tuple(data[key]):
                        e["不一致"].append(f"{m}: 文字 {f1}/{p1} vs 解析 {data[key][0]}/{data[key][1]}")
                    break
    # 與總體統計資料庫轉載的勞動部統計（月中）比對：只有公布日為 16 日左右的月份才對得上
    mirror, st = sdmx_load(RAW / "dgbas_sdmx" / "A041205010_furlough_mirror.json")
    cmp = []
    for m, (date, data, text) in parsed.items():
        if date.year >= 2023 and 14 <= date.day <= 19:
            mid = mirror.get(("3",), {}).get(m)
            if mid is not None:
                cmp.append({"月份": m, "公布日": date.isoformat(), "csv(PDF)": data["total"][1], "總體統計資料庫月中實際實施人數": mid, "一致": data["total"][1] == mid})
    return {"內部一致性": "各行業加總=總計、製造業細項加總=製造業、位置解析與首頁文字一致", "月數": len(parsed), "不一致": bad,
            "文字比對": tc, "對照資料庫月中": cmp}


def check_mortgage(ser):
    mirror, st = sdmx_load(RAW / "dgbas_sdmx" / "A093004020_mortgage_mirror.json")
    m = mirror[("2", "2")]
    diffs = [(k, v, m.get(k)) for k, v in ser.items() if START <= (int(k[:4]), int(k[5:])) and m.get(k) is not None and abs(m[k] - v) > 1e-9]
    n = sum(1 for k in ser if m.get(k) is not None)
    # PDF 版獨立抽樣
    import pdfplumber
    pdfchk = []
    with pdfplumber.open(RAW / "cbc" / "5newloan.pdf") as pdf:
        txt = "\n".join(p.extract_text() or "" for p in pdf.pages)
    for k in ("2019-12", "2022-07", "2024-11", "2026-09"):
        y, mo = int(k[:4]), int(k[5:])
        mm = re.search(rf"^{y-1911}/0?{mo}\s+[\d,]+\s+([\d.]+)", txt, flags=re.M)
        pdfchk.append({"月份": k, "csv(ODS)": ser.get(k), "央行PDF": float(mm.group(1)) if mm else None,
                       "一致": bool(mm) and abs(float(mm.group(1)) - ser.get(k, -1)) < 1e-9})
    return {"對照資料庫": "總體統計資料庫 A093004020（轉載央行）", "比對月數": n, "不一致": diffs, "央行PDF抽查": pdfchk}


def check_taiex(rows):
    out = []
    for p in sorted((RAW / "twse").glob("MI_5MINS_HIST_*.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        ci = d["fields"].index("收盤指數")
        n = bad = 0
        for r in d["data"]:
            y, m, dd = (int(x) for x in r[0].split("/"))
            date = dt.date(y + 1911, m, dd)
            v = float(r[ci].replace(",", ""))
            n += 1
            if rows.get(date) != v:
                bad += 1
        out.append({"月份": p.stem[-6:], "對照端點": "MI_5MINS_HIST（發行量加權股價指數歷史資料）", "交易日數": n, "不一致": bad})
    return out


# 從薪情平臺查詢結果頁（瀏覽器 DOM，2026-11-08）直接讀出的加班工時，與 ODS 檔對照（前三列）
WEB_VIEW_OVERTIME = {
    "2019-12": [8.1, 13.6, 4.4, 15.3, 20.4, 11.4, 12.0, 5.6, 3.9, 4.3, 3.8, 9.6, 3.0, 1.8, 3.8, 3.0, 3.5, 7.9, 1.8, 4.9, 1.6, 2.8],
    "2020-01": [8.1, 12.6, 6.1, 14.2, 21.4, 9.5, 11.1, 5.3, 3.5, 4.9, 4.4, 9.9, 5.7, 1.7, 3.3, 3.7, 4.0, 8.0, 1.5, 6.1, 4.5, 3.0],
    "2020-02": [7.9, 13.0, 5.1, 14.6, 22.5, 9.4, 10.4, 5.5, 3.6, 4.4, 3.9, 8.9, 2.9, 2.2, 3.4, 2.9, 5.2, 7.8, 1.4, 5.3, 1.4, 2.6],
}
WEB_VIEW_ORDER = ["all_industries", "industry_sector", "mining", "manufacturing", "electronic_parts",
                  "computer_electronics_optical", "electricity_gas", "water_waste", "construction", "services_sector",
                  "wholesale_retail", "transport_storage", "accommodation_food", "information_communication",
                  "finance_insurance", "real_estate", "professional_scientific_tech", "support_services", "education",
                  "health_social_work", "arts_recreation", "other_services"]


def check_overtime_webview(col):
    mine = {(s, m): v for s, m, v, u, r in col.rows}
    res = []
    for mth, vals in WEB_VIEW_OVERTIME.items():
        ok = all(mine.get((f"overtime_hours_{k}", mth)) == v for k, v in zip(WEB_VIEW_ORDER, vals))
        res.append({"月份": mth, "欄數": len(vals), "與查詢結果頁一致": ok})
    return res


# ───────────────────────── 輸出 ─────────────────────────

IND_ZH = {en: zh for zh, en in INDUSTRY_EARN.items()}
FUR_ZH = {en: zh for zh, en in reversed(FURLOUGH_KEYS)}
FUR_ZH.update({
    "information_communication": "出版、影音製作、傳播及資通訊服務業",
    "public_admin": "公共行政及國防；強制性社會安全",
    "health_social_work": "醫療保健及社會工作服務業",
    "construction": "營建工程業（2022 年前的公告稱營造工程業）",
    "education": "教育業",
    "other_services": "其他服務業",
})

# 人工對照：2026-11-08 開啟 PDF 首頁，把折行的行業列（文字抽取容易錯位）逐項讀出的實施人數。
MANUAL_FURLOUGH = {
    "2020-04": {"information_communication": 323, "professional_scientific_tech": 713, "support_services": 1492,
                "public_admin": 0, "health_social_work": 29, "arts_recreation": 704, "other_services": 100,
                "education": 20, "construction": 130, "wholesale_retail": 3386, "transport_storage": 642,
                "accommodation_food": 4559, "real_estate": 42, "finance_insurance": 0},
    "2023-10": {"information_communication": 45, "professional_scientific_tech": 57, "support_services": 83,
                "public_admin": 0, "health_social_work": 7, "arts_recreation": 0, "other_services": 10,
                "education": 0, "construction": 72, "wholesale_retail": 871, "transport_storage": 7,
                "accommodation_food": 4, "real_estate": 2, "finance_insurance": 0},
    "2026-10": {"information_communication": 0, "professional_scientific_tech": 2, "support_services": 2,
                "public_admin": 0, "health_social_work": 0, "arts_recreation": 2, "other_services": 1,
                "education": 0, "construction": 20, "wholesale_retail": 216, "transport_storage": 5,
                "accommodation_food": 6, "real_estate": 0, "finance_insurance": 0},
}


def _cov(summary, name):
    e = summary[name]
    return {"first": e["first"], "last": e["last"], "n": e["n"]}


def _taiex_dates():
    with open(OUT / "taiex_daily.csv", encoding="utf-8") as f:
        return [r["date"] for r in csv.DictReader(f)]


def write_sources(summary, ver, wage_inferred, wage_rel):
    """產生 data/lived/sources.yaml：每個 series 的來源、定義、單位、發布規則、核對紀錄。"""
    cpi = ver["cpi"]
    cpi_per = cpi["csv_vs_由指數自算"]
    spot_by = {}
    for r in cpi["抽查_表1原值"]:
        spot_by.setdefault(r["series"], []).append(
            {"month": r["月份"], "csv": r["csv"], "官方表1": r["新聞稿表1"], "一致": r["一致"]})
    narrative = {  # 手動對照：2026-09 新聞稿 PDF（news11509.pdf）內文，2026-11-08 讀取
        "cpi_all_yoy": 2.73, "cpi_food_yoy": 2.64, "cpi_dining_out_yoy": 3.04,
        "cpi_vegetable_yoy": 4.93, "cpi_rent_yoy": 1.72, "cpi_fuel_yoy": 12.72}
    mine = {}
    with open(OUT / "monthly.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            mine[(r["series"], r["month"])] = float(r["value"])

    series = {}
    cpi_names = {
        "cpi_all_yoy": ("消費者物價總指數年增率", "總指數"),
        "cpi_food_yoy": ("食物類年增率", "食物類"),
        "cpi_vegetable_yoy": ("蔬菜年增率", "基本分類 7.蔬菜"),
        "cpi_dining_out_yoy": ("外食費年增率", "基本分類 17.外食費"),
        "cpi_fuel_yoy": ("油料費年增率", "基本分類 2.油料費"),
        "cpi_rent_yoy": ("房租年增率", "基本分類 1.房租"),
    }
    for name, (zh, label) in cpi_names.items():
        v = [{"對照": "新聞稿表 1 原檔重新解析（抽查月份）", "抽查": spot_by.get(name, [])},
             {"對照": "總體統計資料庫指數（兩位小數）自算年增率，全期逐月", **cpi_per[name]},
             {"對照": "新聞稿 PDF 內文（news11509.pdf，2026-09）", "month": "2026-09", "csv": mine[(name, "2026-09")],
              "內文": narrative[name], "一致": mine[(name, "2026-09")] == narrative[name]}]
        if name == "cpi_all_yoy":
            v.append({"對照": "新聞稿標題的 CPI 年增率，全期逐月", **cpi["總指數_vs_新聞稿標題"]})
        series[name] = {
            "name": zh,
            "definition": f"消費者物價指數「{label}」與上年同月比較的變動率。取自新聞稿表 1「消費者物價指數變動分析表」的官方值（官方用未四捨五入的指數計算；用兩位小數的指數自算，蔬菜最多差 0.54 點、房租 0.28 點，所以不用自算值）。",
            "unit": "%",
            "sources": [
                {"url": "https://www.stat.gov.tw/News.aspx?n=2668&sms=10980", "說明": "主計總處物價指數新聞稿列表（發布日期、標題）"},
                {"url": "https://ws.dgbas.gov.tw/001/Upload/463/relfile/10980/<新聞稿編號>/t<民國年><月>_1.ods", "說明": "各月新聞稿的表 1（逐月下載）。例：https://ws.dgbas.gov.tw/001/Upload/463/relfile/10980/236759/t11509_1.ods"},
                {"url": "https://nstatdb.dgbas.gov.tw/dgbasall/webMain.aspx?sdmx/A030101015/1+2+13+27+37+56...M.&startTime=2018-M12&endTime=2026-M10", "說明": "總體統計資料庫「消費者物價基本分類指數」A030101015（只用來核對）"},
            ],
            "table": "表 1　消費者物價指數變動分析表，欄「本月指數與各期比較 / 與上年同月比較」",
            "index_base": "民國 105 年=100（2019-12 至 2022-12 的新聞稿）、民國 110 年=100（2023-01 起）",
            "release": {"rule": "每月 5 至 9 日左右發布上月資料（實際 2019-12 至 2026-10 為次月 5 至 11 日）", "basis": "exact（新聞稿發布日期）"},
            "fetched": FETCHED,
            "coverage": _cov(summary, name),
            "verification": v,
        }
    series["unemployment_rate"] = {
        "name": "失業率（未經季節調整）",
        "definition": "人力資源調查的失業率（失業人數／勞動力），原始值，不是季調失業率。",
        "unit": "%",
        "sources": [
            {"url": "https://nstatdb.dgbas.gov.tw/dgbasall/webMain.aspx?sdmx/A040107010/12.1..M.&startTime=2019-M12&endTime=2026-M10", "說明": "總體統計資料庫「人力資源主要指標」A040107010，指標 12 失業率(%)、性別 合計"},
            {"url": "https://www.stat.gov.tw/News.aspx?n=2706&sms=10980", "說明": "主計總處就業失業統計新聞稿列表（發布日期；標題含失業率，用來逐月核對）"},
        ],
        "table": "人力資源主要指標 → 失業率(%)",
        "release": {"rule": "每月 22 至 26 日左右發布上月資料（實際 2019-12 至 2026-09 多在次月 18 至 29 日，2021-05 的資料因三級警戒延到 2021-07-06）", "basis": "exact（新聞稿發布日期）"},
        "fetched": FETCHED,
        "coverage": _cov(summary, "unemployment_rate"),
        "note": "2026-10 的失業率預計 2026-11-23 發布，擷取當日（2026-11-08）還沒有，所以不收。",
        "verification": [ver["unemployment"],
                         {"對照": "總體統計資料庫首頁顯示（2026-11-08 瀏覽）", "month": "2026-09",
                          "csv": mine[("unemployment_rate", "2026-09")], "頁面": 3.36}],
    }
    web = ver["overtime_webview"]
    mfg_chk = ver["earnings"]["overtime_manufacturing_vs_press_table8"]
    wage_chk = ver["earnings"]["regular_wage_yoy_vs_dgbas_levels"]
    earn_src = [
        {"url": "https://earnings.dgbas.gov.tw/query_payroll_C.aspx", "說明": "主計總處薪情平臺「查詢系統」。表單送出後用頁面的「下載 ODS」取得 data/raw/lived/earnings/*.ods（查詢條件見 README）"},
        {"url": "https://www.stat.gov.tw/News.aspx?n=2724&sms=10980", "說明": "薪資及生產力統計新聞稿列表（發布日期）"},
    ]
    dec_months = sorted(k for k in wage_inferred if k >= "2019-12")
    release_earn = {
        "rule": "每月 10 至 17 日左右發布，資料月份為前 2 個月（例：2026-08 的資料在 2026-10-15 發布）",
        "basis": "exact（新聞稿發布日期）；12 月資料與全年統計一併發布，採全年新聞稿日期，屬推定：" + "、".join(dec_months)}
    for en, zh in IND_ZH.items():
        name = f"overtime_hours_{en}"
        v = [{"對照": "薪情平臺查詢結果頁（瀏覽器 DOM，2026-11-08）逐欄比對 22 個行業", "結果": web}]
        if en == "manufacturing":
            v.append({"對照": "薪資及生產力統計新聞稿表 8（115 年 7 月新聞稿，2026-09-14 發布）製造業加班工時，2026-01 至 2026-07",
                      "結果": mfg_chk,
                      "說明": "2026-07 新聞稿表標 Ⓟ（初步值）18.0，其後修正為 17.9；本檔是 2026-11-08 的最新版本"})
        series[name] = {
            "name": f"{zh}受僱員工每人每月加班工時",
            "definition": "薪資及生產力統計的「加班工時」：受僱員工每人每月平均加班工時（小時）。行業別為主計總處行業標準分類大類，性別總計、僱用型態總計。",
            "unit": "hours_per_person_month",
            "sources": earn_src,
            "table": "薪情平臺 查詢系統：統計項「受僱員工人數、工時 → 加班工時」(sITEM=B06)，資料屬性「統計值」(sDataProp=V)，行業 sIND_CODE=" + EARN_CODES[en],
            "release": release_earn,
            "fetched": FETCHED,
            "coverage": _cov(summary, name),
            "note": "各月數值是擷取當日的版本（官方會修正前幾個月的初步值）。",
            "verification": v,
        }
        name = f"regular_wage_yoy_{en}"
        series[name] = {
            "name": f"{zh}每人每月經常性薪資年增率",
            "definition": "每人每月經常性薪資（不含加班費、獎金等）較上年同月的增減率，薪情平臺「較上年同期增減率」。108 年行業擴增，官方 108 年的數據不與 107 年比較，所以 2019-12 起部分行業沒有值。",
            "unit": "%",
            "sources": earn_src + [{"url": "https://nstatdb.dgbas.gov.tw/dgbasall/webMain.aspx?sdmx/A046301010/<行業>.1..M.&startTime=2018-M12&endTime=2026-M10", "說明": "總體統計資料庫「每人每月經常性薪資」A046301010（只用來核對年增率）"}],
            "table": "薪情平臺 查詢系統：統計項「薪資 → 每人每月經常性薪資」(sITEM=A02)，資料屬性「較上年同期增減率」(sDataProp=RRV)，行業 sIND_CODE=" + EARN_CODES[en],
            "release": release_earn,
            "fetched": FETCHED,
            "coverage": _cov(summary, name),
            "verification": [wage_chk],
        }
    fur = ver["furlough"]
    fur_tc = fur["文字比對"]
    fur_src = [{"url": MOL_PAGE, "說明": "勞動部「因應景氣影響勞雇雙方協商減少工時統計」公告頁，逐期 PDF（表：勞雇雙方協商減少工時－按行業分）"}]
    fur_release = {"rule": "2024 年起每月 1~3 日與 16~18 日各公布一次；2020-04 至 2023-12 約每週至每兩週公布。每月取當月最後一次公布", "basis": "exact（PDF 的公布日）"}
    fur_note = ("2020-04-01 是勞動部網站上最早一期，2019-12 至 2020-03 沒有公告，留空。"
                "2024 年起每月最後一次公布是 16 日左右，反映月中狀況；月底狀況在下個月初公布。PDF 的「-」記為 0。")
    internal = {"對照": "PDF 內部一致性（各行業加總=總計、製造業細項加總=製造業、座標解析=首頁文字）", "月數": fur["月數"], "不一致": fur["不一致"]}
    series["furlough_persons"] = {
        "name": "實施減班休息（勞雇雙方協商減少工時）人數合計",
        "definition": "各勞工行政主管機關通報、實際實施減少工時的勞工人數，按行業分表的總計列。",
        "unit": "persons", "sources": fur_src, "table": "勞雇雙方協商減少工時－按行業分，總計／實施人數",
        "release": fur_release, "fetched": FETCHED, "coverage": _cov(summary, "furlough_persons"), "note": fur_note,
        "verification": [internal,
                         {"對照": "總體統計資料庫轉載的勞動部統計（A041205010 實際實施人數_月中），公布日在 14~19 日的月份",
                          "筆數": len(fur["對照資料庫月中"]),
                          "不一致": [c for c in fur["對照資料庫月中"] if not c["一致"]], "樣本": fur["對照資料庫月中"][:3]}],
    }
    series["furlough_firms"] = {
        "name": "實施減班休息事業單位家數合計", "definition": "同上表總計列的家數。", "unit": "firms", "sources": fur_src,
        "table": "勞雇雙方協商減少工時－按行業分，總計／家數", "release": fur_release, "fetched": FETCHED,
        "coverage": _cov(summary, "furlough_firms"), "note": fur_note, "verification": [internal],
    }
    for _, en in FURLOUGH_KEYS:
        name = f"furlough_persons_{en}"
        if en == "total" or name in series or name not in summary:
            continue
        tc = fur_tc.get(en)
        extra = "（製造業細項：公告另列金屬機電、資訊電子、化學、民生工業四類。）" if en.startswith("manufacturing_") else ""
        series[name] = {
            "name": f"{FUR_ZH[en]}實施減班休息人數", "definition": "按行業分表該行業的實際實施人數。", "unit": "persons",
            "sources": fur_src, "table": "勞雇雙方協商減少工時－按行業分，該行業／實施人數",
            "release": fur_release, "fetched": FETCHED, "coverage": _cov(summary, name), "note": fur_note + extra,
            "verification": [{"對照": "PDF 首頁文字同一行的「行業名 家數 人數」獨立比對（折行的行業名略過）",
                              **(tc or {"比對月數": 0, "說明": "行業名在 PDF 折行，無法用同一行文字比對"})},
                             {"對照": "人工讀 PDF 首頁（2020-04-24、2023-10-24、2026-10-16 三期）",
                              "結果": [{"month": mth, "csv": mine.get((name, mth)), "PDF": vals[en],
                                        "一致": mine.get((name, mth)) == vals[en]}
                                       for mth, vals in MANUAL_FURLOUGH.items() if en in vals]},
                             internal],
        }
    mt = ver["mortgage"]
    series["mortgage_rate_new"] = {
        "name": "五大銀行新承做購屋貸款利率",
        "definition": "中央銀行統計：五大銀行（臺銀、合庫、土銀、華銀、一銀）當月新承做購屋貸款的加權平均利率（年息百分比）。",
        "unit": "%",
        "sources": [
            {"url": "https://www.cbc.gov.tw/tw/cp-528-1079-B4682-1.html", "說明": "中央銀行「五大銀行新承做放款金額與利率」頁，下載 5newloan.ods / 5newloan.pdf（統計表，民國 83 年 7 月起）"},
            {"url": "https://nstatdb.dgbas.gov.tw/dgbasall/webMain.aspx?sdmx/A093004020/2.2..M.&startTime=2019-M12&endTime=2026-M10", "說明": "總體統計資料庫 A093004020（轉載央行，只用來核對）"},
        ],
        "table": "五大銀行（台銀、合庫銀、土銀、華銀及一銀）新承做放款金額與利率統計表，購屋貸款／利率",
        "release": {"rule": "次月 18 至 23 日左右公布（查得新聞報導的央行公布日：2022-07-22、2025-09-18、2026-07-22）；本檔一律推算為次月 25 日，偏保守",
                    "basis": "inferred（推算）"},
        "fetched": FETCHED,
        "coverage": _cov(summary, "mortgage_rate_new"),
        "note": "2026-10 的數字約在 2026-11-18 至 23 日公布，擷取當日還沒有，所以不收。",
        "verification": [{"對照": mt["對照資料庫"], "比對月數": mt["比對月數"], "不一致": mt["不一致"]},
                         {"對照": "央行 5newloan.pdf 文字（另一種檔案格式）", "抽查": mt["央行PDF抽查"]}],
    }
    tdates = _taiex_dates()
    doc = {
        "meta": {
            "擷取日期": FETCHED,
            "產生方式": "uv run python scripts/build_lived_data.py all（解析 data/raw/lived/ 的原始檔）",
            "released欄": "資料首次公布日。exact＝新聞稿或公告上的日期；inferred＝依固定規則推算（見各 series 的 release.basis）。數值為擷取日的最新版本，官方事後可能修正前幾個月的初步值。",
            "行業對照": "overtime_hours_<行業>、regular_wage_yoy_<行業> 見 industry_map.earnings；furlough_persons_<行業> 見 industry_map.furlough。",
            "taiex_daily": {
                "file": "taiex_daily.csv",
                "definition": "發行量加權股價指數每日收盤（點）",
                "sources": [{"url": "https://www.twse.com.tw/rwd/zh/afterTrading/FMTQIK?date=<YYYYMM>01&response=json", "說明": "證交所「每日市場成交資訊」，欄「發行量加權股價指數」，逐月下載"}],
                "release": "收盤後當日公布",
                "fetched": FETCHED,
                "coverage": {"first": min(tdates), "last": max(tdates), "n": len(tdates)},
                "verification": ver["taiex"],
            },
        },
        "industry_map": {
            "earnings": {en: {"中文": zh, "薪情平臺sIND_CODE": EARN_CODES[en]} for zh, en in INDUSTRY_EARN.items()},
            "furlough": FUR_ZH,
        },
        "series": series,
    }
    missing = [s for s in summary if s not in series]
    assert not missing, missing
    with open(OUT / "sources.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(doc, f, allow_unicode=True, sort_keys=False, width=120)


def main_build():
    OUT.mkdir(parents=True, exist_ok=True)
    col = Collector()
    cpi_computed, cpi_rel = build_cpi(col)
    un_ser, un_rel = build_unemployment(col)
    ot, wg, wage_rel, wage_inferred = build_earnings(col)
    furl = build_furlough(col)
    mort = build_mortgage(col)
    taiex = build_taiex()

    rows = sorted(col.rows, key=lambda r: (r[0], r[1]))
    with open(OUT / "monthly.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["series", "month", "value", "unit", "released"])
        for s, m, v, u, r in rows:
            w.writerow([s, m, fmt(v), u, r])
    with open(OUT / "taiex_daily.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["date", "close"])
        for d, v in taiex.items():
            w.writerow([d.isoformat(), f"{v:.2f}"])

    # 統計
    summary = {}
    for s, m, v, u, r in rows:
        e = summary.setdefault(s, {"unit": u, "n": 0, "first": m, "last": m})
        e["n"] += 1
        e["first"] = min(e["first"], m)
        e["last"] = max(e["last"], m)

    ver = {
        "cpi": check_cpi(col, cpi_computed, cpi_rel),
        "unemployment": check_unemployment(col, un_rel),
        "earnings": check_earnings(col, ot, wg),
        "overtime_webview": check_overtime_webview(col),
        "furlough": check_furlough(col, furl),
        "mortgage": check_mortgage(mort),
        "taiex": check_taiex(taiex),
    }
    write_sources(summary, ver, wage_inferred, wage_rel)
    print(f"monthly.csv：{len(rows)} 列，{len(summary)} 個 series；taiex_daily.csv：{len(taiex)} 個交易日")
    return summary, ver, wage_inferred


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "all"
    if cmd in ("fetch", "all"):
        do_fetch()
    if cmd in ("build", "all"):
        main_build()
