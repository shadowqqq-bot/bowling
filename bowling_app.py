import base64
import os
import re
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime
from github import Github, GithubException
from io import StringIO
import streamlit.components.v1 as components

# 사진 선택 버튼 (photo_picker/index.html). 저장소에 폴더가 없으면 예전 업로드 칸으로 대체
_PICKER_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "photo_picker")
photo_picker = components.declare_component("photo_picker", path=_PICKER_DIR) if os.path.isdir(_PICKER_DIR) else None

st.set_page_config(page_title="볼링 에버리지 트래커", page_icon="🎳", layout="wide",
                   initial_sidebar_state="collapsed")
# v3: 휴대폰은 앱주소/?embed=true 로 열면 Streamlit Cloud의 "Manage app" 버튼이 사라짐

DATA_FILE = "bowling_records.csv"
LESSON_FILE = "bowling_lessons.csv"
BALL_FILE = "bowling_balls.csv"
DEFAULT_ALLEY = "덕우스핀볼링장"
NO_BALL = "(선택 안 함)"

BALL_COLS = ['제조사', '품명', '코어', '커버스톡', 'TYPE', '마감', 'RG', 'DIFF', 'ASY', '메모']
BALL_NUM_COLS = ['RG', 'DIFF', 'ASY']

# ───────────────────────── 하단 메뉴바 (AppSheet 스타일) ─────────────────────────
PAGES = ["home", "input", "records", "analysis", "lesson", "ball"]
PAGE_LABELS = {   # 줄바꿈 앞 = 아이콘(크게), 뒤 = 메뉴 이름
    "home": "🏠\n홈", "input": "➕\n입력", "records": "📋\n기록",
    "analysis": "🎯\n분석", "lesson": "📝\n레슨", "ball": "🎳\n볼링공",
}
PAGE_TITLES = {
    "home": "에버리지 현황", "input": "새 게임 기록", "records": "기록 조회·수정",
    "analysis": "프레임 분석", "lesson": "레슨 일지", "ball": "볼링공 관리",
}

APP_CSS = """<style>
/* 본문: 위 여백 줄이고, 아래는 메뉴바에 가리지 않게 비워 둠 */
.block-container{padding-top:2.8rem !important;padding-bottom:7rem !important;}
@media (max-width:640px){
  .block-container{padding-left:.8rem !important;padding-right:.8rem !important;}
  .block-container h2{font-size:1.25rem !important;}
  .block-container h3{font-size:1.1rem !important;}   /* 소제목이 휴대폰에서 너무 크게 보이지 않게 */
}
.apptitle{font-size:1.15rem;font-weight:700;margin:0 0 .4rem 0;}

/* 화면 맨 아래 고정 메뉴바 */
.st-key-bottom_nav{position:fixed !important;left:0;right:0;bottom:0;z-index:1000;
  background:#ffffff;border-top:1px solid rgba(128,128,128,.28);box-shadow:0 -2px 10px rgba(0,0,0,.08);
  padding:4px 6px calc(4px + env(safe-area-inset-bottom)) 6px !important;}
@media (prefers-color-scheme: dark){.st-key-bottom_nav{background:#0e1117;}}
.st-key-bottom_nav [data-testid="stElementContainer"],
.st-key-bottom_nav .element-container,
.st-key-bottom_nav [data-testid="stRadio"]{width:100% !important;}
.st-key-bottom_nav div[role="radiogroup"]{display:flex !important;flex-wrap:nowrap !important;gap:2px !important;
  width:100%;max-width:640px;margin:0 auto;}
/* 메뉴 버튼 (최신 Streamlit: stRadioOption / 구버전: data-baseweb="radio" 둘 다 지원) */
.st-key-bottom_nav div[role="radiogroup"] > div{flex:1 1 0 !important;min-width:0;}
.st-key-bottom_nav [data-testid="stRadioOption"],
.st-key-bottom_nav label[data-baseweb="radio"]{flex:1 1 0 !important;width:100%;min-width:0;justify-content:center;
  margin:0 !important;padding:5px 0 !important;border-radius:10px;cursor:pointer;}
.st-key-bottom_nav [data-testid="stRadioOption"] > div{width:100%;justify-content:center;gap:0 !important;}
.st-key-bottom_nav [data-testid="stRadioOption"] > div > div:first-child,
.st-key-bottom_nav label[data-baseweb="radio"] > div:first-child{display:none !important;}   /* 동그라미 숨김 */
.st-key-bottom_nav label[data-baseweb="radio"] > div:last-child{padding-left:0 !important;width:100%;}
.st-key-bottom_nav [data-testid="stMarkdownContainer"]{width:100%;}
.st-key-bottom_nav label p{font-size:.7rem !important;line-height:1.25;text-align:center;white-space:pre-line;margin:0;}
.st-key-bottom_nav label p::first-line{font-size:1.3rem;}
.st-key-bottom_nav [data-testid="stRadioOption"][data-selected="true"],
.st-key-bottom_nav label:has(input:checked){background:rgba(255,75,75,.13);}
.st-key-bottom_nav [data-testid="stRadioOption"][data-selected="true"] p,
.st-key-bottom_nav label:has(input:checked) p{color:#ff4b4b;font-weight:700;}

/* 저장 완료 알림이 메뉴바에 가리지 않게 */
[data-testid="stToastContainer"]{bottom:5.5rem !important;}
</style>"""
st.markdown(APP_CSS, unsafe_allow_html=True)

# 메뉴를 옮겨도 필터 선택값이 유지되도록 (화면에 안 그려진 위젯 값은 원래 지워짐)
for _k in ("f_mode", "f_period", "f_alley", "an_ball", "an_range"):
    if _k in st.session_state:
        st.session_state[_k] = st.session_state[_k]

try:
    _nav_box = st.container(key="bottom_nav")   # Streamlit 1.39+ : CSS로 화면 아래에 고정
except TypeError:
    _nav_box = st.container()                   # 구버전: 화면 위쪽 가로 메뉴로 표시
with _nav_box:
    _qp = st.query_params.get("p", "home")
    page = st.radio("메뉴", PAGES, format_func=PAGE_LABELS.get, horizontal=True,
                    index=PAGES.index(_qp) if _qp in PAGES else 0,
                    key="nav", label_visibility="collapsed")
if st.query_params.get("p") != page:      # 보던 메뉴를 주소에 기억 (새로고침해도 그 메뉴로 열림)
    st.query_params["p"] = page

st.markdown(f"<div class='apptitle'>🎳 김형용 · {PAGE_TITLES[page]}</div>", unsafe_allow_html=True)


# ───────────────────────── 공통 유틸 ─────────────────────────
def stretch(func, *args, **kwargs):
    """최신 Streamlit은 width="stretch", 구버전은 use_container_width=True 를 사용."""
    try:
        return func(*args, width="stretch", **kwargs)
    except Exception:
        return func(*args, use_container_width=True, **kwargs)


def show_chart(fig):
    """휴대폰용 그래프: 여백 축소, 확대/드래그 잠금(스크롤할 때 그래프가 끌려가지 않게), 툴바 숨김."""
    fig.update_layout(margin=dict(l=8, r=8, t=48, b=8), title_font_size=15, dragmode=False)
    fig.update_xaxes(fixedrange=True)
    fig.update_yaxes(fixedrange=True)
    stretch(st.plotly_chart, fig, config={"displayModeBar": False})


def flash(msg, icon="✅"):
    """st.rerun() 이후에도 보이도록 토스트 메시지를 예약."""
    st.session_state["_flash"] = (msg, icon)


if "_flash" in st.session_state:
    _msg, _icon = st.session_state.pop("_flash")
    st.toast(_msg, icon=_icon)


# ───────────────────────── GitHub 입출력 ─────────────────────────
ALL_CSV_FILES = [DATA_FILE, LESSON_FILE, BALL_FILE]  # (구속/이론 CSV는 GitHub에 그대로 남아 있음)


def _open_repo(token, repo_name):
    """저장소 객체를 만든다. lazy=True 면 '저장소 확인' 용 API 호출을 하지 않는다."""
    g = Github(token)
    try:
        return g.get_repo(repo_name, lazy=True)
    except TypeError:  # 구버전 PyGithub
        return g.get_repo(repo_name)


@st.cache_resource
def get_github_repo():
    return _open_repo(st.secrets["GITHUB_TOKEN"], st.secrets["REPO_NAME"])


def _fetch_one(token, repo_name, filename):
    """(파일명, (내용, sha)). 파일이 없으면 (None, None). 스레드마다 별도 Github 객체를 쓴다."""
    repo = _open_repo(token, repo_name)
    try:
        fc = repo.get_contents(filename)
    except GithubException as e:
        if e.status == 404:
            return filename, (None, None)
        raise
    return filename, (fc.decoded_content.decode("utf-8"), fc.sha)


@st.cache_data(ttl=3600, show_spinner="GitHub에서 데이터를 불러오는 중...")
def _fetch_all(_token, _repo_name):
    """CSV 파일들을 동시에 읽는다 (차례대로 읽을 때보다 훨씬 빠름). 오류는 캐시되지 않는다."""
    with ThreadPoolExecutor(max_workers=len(ALL_CSV_FILES)) as ex:
        return dict(ex.map(lambda f: _fetch_one(_token, _repo_name, f), ALL_CSV_FILES))


def _load_all():
    try:
        return _fetch_all(st.secrets["GITHUB_TOKEN"], st.secrets["REPO_NAME"])
    except GithubException as e:
        msg = f"GitHub에서 데이터를 불러오지 못했습니다 (오류 {e.status})."
    except Exception as e:
        msg = f"GitHub 연결 설정(secrets)이나 네트워크를 확인해 주세요: {e}"
    st.error(msg)
    if st.button("🔄 다시 시도", key="retry_load"):
        st.cache_data.clear()
        st.rerun()
    st.stop()


ALL_DATA = _load_all()


def load_csv(filename, default_columns):
    text, sha = ALL_DATA.get(filename, (None, None))
    if not text or not text.strip():
        return pd.DataFrame(columns=default_columns), sha

    df = pd.read_csv(StringIO(text))
    for col in default_columns:
        if col not in df.columns:
            df[col] = ""
    return df, sha


def save_csv_to_github(df, filename, sha, commit_msg="데이터 업데이트"):
    """저장 성공 여부를 반환. 충돌/오류 시 메시지를 띄우고 False."""
    out = df.copy()
    for col in ('Date', '날짜'):
        if col in out.columns:
            out[col] = pd.to_datetime(out[col], errors='coerce').dt.strftime('%Y-%m-%d')
    if 'AllCover' in out.columns:
        out['AllCover'] = pd.to_numeric(out['AllCover'], errors='coerce').astype('Int64')  # 1 / 0 / 빈칸(미기록)
    csv_content = out.to_csv(index=False)
    try:
        repo = get_github_repo()
        if sha:
            repo.update_file(filename, commit_msg, csv_content, sha)
        else:
            repo.create_file(filename, f"{filename} 첫 생성", csv_content)
    except GithubException as e:
        st.cache_data.clear()
        if e.status in (409, 422):
            st.error("⚠️ 다른 기기/탭에서 먼저 수정된 데이터가 있습니다. 화면을 새로고침한 뒤 다시 시도해 주세요.")
        else:
            st.error(f"GitHub 저장 실패 (오류 {e.status}). 잠시 후 다시 시도해 주세요.")
        return False
    st.cache_data.clear()
    return True


def add_row(df, row, prepend=False):
    new = pd.DataFrame([row])
    if df.empty:
        return new
    return pd.concat([new, df] if prepend else [df, new], ignore_index=True)


def is_valid_score(token):
    return token.isascii() and token.isdigit() and 0 <= int(token) <= 300


def _allcover_pct(s):
    """기록된(1/0) 게임만 대상으로 한 올커버 비율(%). 기록이 없으면 NaN."""
    s = s.dropna()
    return s.mean() * 100 if len(s) else np.nan


def summarize(frame, key, sort=False):
    out = frame.groupby(key, sort=sort).agg(
        게임수=('Score', 'count'),
        에버리지=('Score', 'mean'),
        최고점수=('Score', 'max'),
        최저점수=('Score', 'min'),
        표준편차=('Score', 'std'),
        **{'200+비율(%)': ('Score', lambda s: (s >= 200).mean() * 100),
           '올커버(%)': ('AllCover', _allcover_pct)}
    ).reset_index()
    for c in ['에버리지', '표준편차', '200+비율(%)', '올커버(%)']:
        out[c] = out[c].round(1)
    return out


def metric_grid(items):
    """휴대폰에서도 2열로 보이는 지표 타일. (st.columns / st.metric 은 좁은 화면에서 세로 1열로 쌓임)
    items: (이름, 값, 평균 대비 증감 또는 None, 보조 설명 또는 None)"""
    css = ("<style>.mgrid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:8px;max-width:560px;}"
           ".mtile{border:1px solid rgba(128,128,128,.28);background:rgba(128,128,128,.10);border-radius:10px;padding:8px 12px;}"
           ".mlabel{font-size:.78rem;opacity:.75;line-height:1.2;}"
           ".mvalue{font-size:1.35rem;font-weight:600;line-height:1.35;}"
           ".msub{font-size:.75rem;line-height:1.2;}</style>")
    tiles = []
    for label, value, delta, sub in items:
        extra = ""
        if delta is not None:
            color = "#09ab3b" if delta >= 0 else "#ff4b4b"
            extra += f"<div class='msub' style='color:{color}'>{'▲' if delta >= 0 else '▼'} {abs(delta):.1f}</div>"
        if sub:
            extra += f"<div class='msub' style='opacity:.65'>{sub}</div>"
        tiles.append(f"<div class='mtile'><div class='mlabel'>{label}</div><div class='mvalue'>{value}</div>{extra}</div>")
    st.markdown(css + "<div class='mgrid'>" + "".join(tiles) + "</div>", unsafe_allow_html=True)


# ───────────────────────── 데이터 로드/정리 ─────────────────────────
base_df, file_sha = load_csv(DATA_FILE, ['Date', 'Alley', 'Score', 'Ball', 'AllCover', 'Frames'])
if not base_df.empty:
    base_df['Date'] = pd.to_datetime(base_df['Date'], errors='coerce')
    base_df['Score'] = pd.to_numeric(base_df['Score'], errors='coerce')
    base_df = base_df.dropna(subset=['Date', 'Score']).copy()
    base_df['Score'] = base_df['Score'].astype(int)
    base_df['Alley'] = base_df['Alley'].fillna('').astype(str)
    base_df['Ball'] = base_df['Ball'].fillna('').astype(str)
    base_df['AllCover'] = pd.to_numeric(base_df['AllCover'], errors='coerce')  # 1=올커버, 0=아님, 빈칸=미기록
    base_df['Frames'] = base_df['Frames'].fillna('').astype(str)  # 프레임별 기호 (예: "X 9/ 8- ...")
    base_df = base_df.sort_values(by='Date', kind='stable').reset_index(drop=True)
base_df = base_df[['Date', 'Alley', 'Score', 'Ball', 'AllCover', 'Frames']]

lesson_df, lesson_sha = load_csv(LESSON_FILE, ['날짜', '주제', '내용'])
lesson_df['날짜'] = pd.to_datetime(lesson_df['날짜'], errors='coerce')
lesson_df = lesson_df.sort_values('날짜', ascending=False, kind='stable', na_position='last').reset_index(drop=True)
lesson_df['날짜'] = lesson_df['날짜'].apply(lambda x: x.date() if pd.notna(x) else None)
for c in ['주제', '내용']:
    lesson_df[c] = lesson_df[c].fillna('').astype(str)

ball_df, ball_sha = load_csv(BALL_FILE, BALL_COLS)
for c in BALL_COLS:
    if c in BALL_NUM_COLS:
        ball_df[c] = pd.to_numeric(ball_df[c], errors='coerce')
    else:
        ball_df[c] = ball_df[c].fillna('').astype(str)
ball_names = list(dict.fromkeys(n for n in ball_df['품명'] if n.strip()))

# 마지막으로 기록한 게임의 볼링장·볼을 입력 기본값으로 사용
LAST_ALLEY = (base_df['Alley'].iloc[-1].strip() if not base_df.empty else "") or DEFAULT_ALLEY
_last_ball = base_df['Ball'].iloc[-1].strip() if not base_df.empty else ""
BALL_CHOICES = [NO_BALL] + ball_names
LAST_BALL_IDX = BALL_CHOICES.index(_last_ball) if _last_ball in BALL_CHOICES else 0


# ───────────────────────── 점수표 사진 인식 (Gemini) ─────────────────────────
MY_NAMES = ["김형용", "형용"]          # 점수표에서 내 줄로 인식할 이름
GEMINI_MODELS = ["gemini-3.5-flash", "gemini-3-flash-preview", "gemini-2.5-flash"]  # 앞에서부터 시도
GEMINI_PROMPT = """This is a photo of a bowling scoring monitor or a printed bowling score sheet.
Read every player row and return JSON.
For each player:
- name: the player name exactly as shown at the left of the row (usually Korean).
- frames: exactly 10 strings with the ball marks shown in frames 1-10 (the upper line of each frame box).
  Use "X" for a strike, "/" for a spare, "-" for a miss (0 pins), "G" for a gutter, "F" for a foul, digits for pin counts.
  Frames 1-9 have 1 or 2 marks (e.g. "X", "9/", "9-", "72"); frame 10 has up to 3 marks (e.g. "9/X", "XXX", "72", "9/G").
  Use "" for a frame that has not been bowled yet.
- score: the cumulative game score shown under frame 10 of that player's row (0-300).
  Do NOT use the H/T or total column (can be far above 300), the small game-count number under the name,
  or any row without a player name (team total rows) - skip those rows entirely.
If unsure about a character, give your best reading."""


def _frame_rolls(frames):
    """프레임 기호 → 프레임별 핀 수 목록. 해석 불가하면 None."""
    if not isinstance(frames, list) or len(frames) != 10:
        return None
    out = []
    for i, f in enumerate(frames):
        marks = [c for c in str(f).upper().replace(" ", "") if c in "X/-GF0123456789"]
        rolls = []
        for c in marks:
            if c == "X":
                rolls.append(10)
            elif c == "/":
                if not rolls or rolls[-1] == 10:
                    return None
                rolls.append(10 - rolls[-1])
            elif c in "-GF":
                rolls.append(0)
            else:
                rolls.append(int(c))
        if i < 9:
            ok = rolls == [10] or (len(rolls) == 2 and sum(rolls) <= 10)
        else:
            ok = 2 <= len(rolls) <= 3 and (len(rolls) == 2) == (rolls[0] + (rolls[1] if len(rolls) > 1 else 0) < 10 and rolls[0] != 10)
        if not ok:
            return None
        out.append(rolls)
    return out


def bowling_score(frames):
    """프레임 기호로 점수 계산 (검증용). 해석 불가하면 None."""
    fr = _frame_rolls(frames)
    if fr is None:
        return None
    flat = [r for f in fr for r in f]
    total, idx = 0, 0
    for i in range(10):
        if i == 9:
            total += sum(fr[9])
        elif fr[i] == [10]:
            total += 10 + sum(flat[idx + 1: idx + 3])
        elif sum(fr[i]) == 10:
            total += 10 + flat[idx + 2]
        else:
            total += sum(fr[i])
        idx += len(fr[i])
    return total


def is_all_cover(frames):
    """모든 프레임이 스트라이크 또는 스페어면 True (10프레임은 첫 두 구 기준). 해석 불가하면 None."""
    fr = _frame_rolls(frames)
    if fr is None:
        return None
    return all(f[0] == 10 or (len(f) > 1 and f[0] + f[1] == 10) for f in fr)


def is_my_name(name):
    n = re.sub(r"\s+", "", str(name))
    return any(m in n for m in MY_NAMES)


def photo_date(img_bytes):
    """사진의 촬영 날짜(EXIF). 없으면 None."""
    try:
        from PIL import Image
        from io import BytesIO
        exif = Image.open(BytesIO(img_bytes)).getexif()
        raw = exif.get_ifd(0x8769).get(36867) or exif.get(306)  # DateTimeOriginal / DateTime
        return datetime.strptime(str(raw)[:19], "%Y:%m:%d %H:%M:%S") if raw else None
    except Exception:
        return None


def shrink_image(img_bytes, mime, max_side=1600):
    """업로드 크기를 줄여 전송·인식 시간을 단축. 점수판 글자는 1600px 정도면 충분히 읽힘. 못 열면 원본 그대로."""
    try:
        from PIL import Image, ImageOps
        from io import BytesIO
        im = ImageOps.exif_transpose(Image.open(BytesIO(img_bytes))).convert("RGB")
        if max(im.size) > max_side:
            im.thumbnail((max_side, max_side))
        buf = BytesIO()
        im.save(buf, "JPEG", quality=85)
        return buf.getvalue(), "image/jpeg"
    except Exception:
        return img_bytes, mime


def gemini_read_sheet(img_bytes, mime, api_key, models):
    """Gemini로 점수표 사진을 읽어 ([{name, frames, score}, ...], 사용한 모델) 반환."""
    import json
    from typing import Optional
    from pydantic import BaseModel
    from google import genai
    from google.genai import types

    class Player(BaseModel):
        name: str
        frames: list[str]
        score: Optional[int] = None

    class Sheet(BaseModel):
        players: list[Player]

    def config(model, thinking=True):
        kw = dict(response_mime_type="application/json", response_schema=Sheet)
        if thinking:   # '생각' 단계를 최소화 → 응답 시간 대폭 단축 (글자 읽기에는 깊은 추론이 필요 없음)
            kw["thinking_config"] = (types.ThinkingConfig(thinking_budget=0) if model.startswith("gemini-2.")
                                     else types.ThinkingConfig(thinking_level=types.ThinkingLevel.LOW))
        if model.startswith("gemini-2."):
            kw["temperature"] = 0
        return types.GenerateContentConfig(**kw)

    # 요청 하나당 최대 45초, 서버 혼잡 시 재시도는 1번만 (무한 대기 방지)
    client = genai.Client(api_key=api_key, http_options=types.HttpOptions(
        timeout=45_000, retry_options=types.HttpRetryOptions(attempts=2, initial_delay=1.0, max_delay=4.0)))
    contents = [types.Part.from_bytes(data=img_bytes, mime_type=mime), GEMINI_PROMPT]
    tried = []
    for model in models:
        for thinking in (True, False):
            try:
                resp = client.models.generate_content(model=model, config=config(model, thinking), contents=contents)
                text = resp.text or ""
                if not text.strip():
                    raise RuntimeError("빈 응답")
                return json.loads(text).get("players", []), model
            except Exception as e:
                msg = str(e)
                low = msg.lower()
                if thinking and "thinking" in low:
                    continue          # 생각 설정을 지원하지 않는 모델 → 설정 없이 재시도
                tried.append(f"[{model}] {type(e).__name__}: {msg[:300]}")
                if any(k in low for k in ("api key not valid", "api_key_invalid", "permission_denied", "403")):
                    raise RuntimeError("API 키가 거부됐어요. Secrets의 GEMINI_API_KEY를 확인해 주세요.\n" + tried[-1])
                break                 # 모델 없음·사용량 초과·서버 혼잡·시간 초과 등 → 다음 모델로
    raise RuntimeError("모든 모델에서 실패했어요.\n" + "\n".join(tried))


class _Photo:
    """업로드된 사진을 세션에 보관하기 위한 간단한 객체 (UploadedFile 과 같은 name/type/getvalue 제공)."""
    def __init__(self, name, type_, data, taken=None):
        self.name, self.type, self._data, self.taken = name, type_, data, taken

    def getvalue(self):
        return self._data


def _exif_text_to_dt(txt):
    """'YYYY:MM:DD HH:MM:SS' → datetime. 없거나 이상하면 None."""
    try:
        return datetime.strptime(str(txt)[:19], "%Y:%m:%d %H:%M:%S") if txt else None
    except Exception:
        return None


def _md5(data):
    import hashlib
    return hashlib.md5(data).hexdigest()


def read_score_photos(files):
    """업로드된 사진들을 동시에 읽어 확인용 표(DataFrame)와 안내 메시지를 만든다."""
    import hashlib
    api_key = str(st.secrets.get("GEMINI_API_KEY", "")).strip()
    ok_model = st.session_state.get("gemini_ok_model")   # 이전에 성공한 모델을 먼저 시도
    models = tuple(dict.fromkeys([m for m in [ok_model, st.secrets.get("GEMINI_MODEL", "")] if m] + GEMINI_MODELS))
    cache = st.session_state.setdefault("ocr_cache", {})  # 같은 사진은 다시 호출하지 않음

    jobs = {}
    for f in files:
        data = f.getvalue()
        h = hashlib.md5(data).hexdigest()
        if h not in cache:
            mime = f.type if f.type in ("image/png", "image/webp", "image/heic", "image/heif") else "image/jpeg"
            jobs[h] = shrink_image(data, mime)

    def work(item):
        h, (b, m) = item
        try:
            return h, gemini_read_sheet(b, m, api_key, models), None
        except Exception as e:
            return h, None, e

    errors = {}
    if jobs:
        with ThreadPoolExecutor(max_workers=min(4, len(jobs))) as ex:   # 여러 장을 동시에 인식
            for h, res, err in ex.map(work, jobs.items()):
                if err is None:
                    cache[h] = res[0]
                    st.session_state["gemini_ok_model"] = res[1]
                else:
                    errors[h] = err

    rows, notes = [], []
    existing = set(zip(base_df['Date'].dt.date, base_df['Score'])) if not base_df.empty else set()
    seen = set()
    for f in files:
        data = f.getvalue()
        h = hashlib.md5(data).hexdigest()
        if h in errors or h not in cache:
            notes.append(f"❌ {f.name}: 인식 실패\n\n```\n{str(errors.get(h, '알 수 없는 오류'))[:1500]}\n```")
            continue
        players = cache[h]
        when = getattr(f, "taken", None) or photo_date(data)   # 사진 선택 버튼이 읽어 온 촬영일 우선
        day = (when or datetime.today()).date()
        mine = [p for p in players if is_my_name(p.get("name", ""))]
        solo = False
        if not mine and len(players) == 1:   # 혼자 친 게임은 이름과 관계없이 내 기록으로 인식
            mine, solo = players, True
        if not mine:
            names = ", ".join(p.get("name", "?") for p in players) or "없음"
            notes.append(f"⚠️ {f.name}: '{' / '.join(MY_NAMES)}' 줄을 찾지 못했어요 (읽힌 이름: {names}). 아래 표에서 직접 골라 주세요.")
        for p in (mine or players):
            frames = [str(x) for x in (p.get("frames") or [])]
            shown, calc = p.get("score"), bowling_score(frames)
            score = shown if isinstance(shown, int) and 0 <= shown <= 300 else calc
            ac = is_all_cover(frames)
            check = ["1인 게임 → 내 기록으로 인식"] if solo else []
            if score is None:
                check.append("점수 못 읽음")
            elif calc is not None and calc != score:
                check.append(f"⚠ 프레임 계산 {calc}점과 다름")
            elif calc is None:
                check.append("⚠ 프레임 기호 확인 필요")
            else:
                check.append("✔ 프레임 계산 일치")
            key = (day, tuple(frames), score)
            dup_batch = key in seen
            seen.add(key)
            dup_saved = (day, score) in existing
            if dup_batch:
                check.append("같은 게임 사진 중복")
            if dup_saved:
                check.append("같은 날 같은 점수 이미 있음")
            rows.append({
                "저장": bool(mine) and score is not None and not dup_batch and not dup_saved,
                "날짜": day, "점수": score,
                "올커버": {True: "O", False: "X"}.get(ac),
                "이름": p.get("name", ""),
                "프레임": " ".join(f or "·" for f in frames),
                "확인": " / ".join(check),
                "_t": when or datetime.max,
            })
    df_out = pd.DataFrame(rows, columns=["저장", "날짜", "점수", "올커버", "이름", "프레임", "확인", "_t"])
    df_out = df_out.sort_values("_t", kind="stable").drop(columns="_t").reset_index(drop=True)
    return df_out, notes


# (v3) 사이드바 없음 — 새로고침 버튼은 '🔎 기간 · 볼링장' 칸 안에 있음
# (v4) 목표 에버리지 삭제


# ───────────────────────── 집계 기준 필터 ─────────────────────────
ALL_ALLEYS, ALL_PERIODS = "전체 볼링장", "전체 기간"
MODES = ["날짜별", "주별", "월별", "연도별"]


def period_label(dates, option):
    if option == "날짜별":
        return dates.dt.strftime('%Y년 %m월 %d일')
    if option == "주별":
        return (dates - pd.to_timedelta(dates.dt.weekday, unit='D')).dt.strftime('%Y년 %m월 %d일(주간)')
    if option == "월별":
        return dates.dt.strftime('%Y년 %m월')
    return dates.dt.strftime('%Y년')


def settings_box():
    """GitHub 새로고침 버튼 (필터 칸 안, 기록이 없을 때는 단독으로 표시)."""
    if st.button("🔄 GitHub 새로고침", key="refresh_btn"):
        st.cache_data.clear()
        st.rerun()


def filter_bar():
    """접이식 '기간·볼링장' 필터를 그리고 (df, df_alley, df_view, stats_df, 집계기준, 기간, 볼링장) 반환.
    기록이 있을 때만 호출."""
    df = base_df.copy()
    df['GameNo'] = df.groupby(df['Date'].dt.date).cumcount() + 1   # 같은 날 몇 번째 게임인지 (입력 순서)
    mode = st.session_state.get("f_mode", MODES[0])
    if mode not in MODES:
        st.session_state.pop("f_mode", None)
        mode = MODES[0]
    df['Period'] = period_label(df['Date'], mode)
    periods = df.groupby('Period')['Date'].max().sort_values(ascending=False).index.tolist()
    alleys = df['Alley'].value_counts().index.tolist()
    # 집계 기준이 바뀌었거나 기록이 지워져 예전 선택값이 목록에 없으면 '전체'로 되돌림
    if st.session_state.get("f_period", ALL_PERIODS) not in [ALL_PERIODS] + periods:
        st.session_state.pop("f_period", None)
    if st.session_state.get("f_alley", ALL_ALLEYS) not in [ALL_ALLEYS] + alleys:
        st.session_state.pop("f_alley", None)

    with st.expander("🔎 기간 · 볼링장", expanded=True):
        st.radio("집계 기준", MODES, horizontal=True, key="f_mode")
        sel_period = st.selectbox(
            "📅 기간", [ALL_PERIODS] + periods, key="f_period",
            format_func=lambda x: x if x == ALL_PERIODS else f"{x} ({(df['Period'] == x).sum()}게임)")
        alley_option = st.selectbox(
            "🏢 볼링장", [ALL_ALLEYS] + alleys, key="f_alley",
            format_func=lambda a: a if a == ALL_ALLEYS else f"{a} ({(df['Alley'] == a).sum()}게임)")
        settings_box()
    st.caption(f"📌 {mode} · {sel_period} · {alley_option}")

    df_alley = df if alley_option == ALL_ALLEYS else df[df['Alley'] == alley_option]
    df_view = df_alley if sel_period == ALL_PERIODS else df_alley[df_alley['Period'] == sel_period]
    stats_df = summarize(df_alley, 'Period', sort=False)
    return df, df_alley, df_view, stats_df, mode, sel_period, alley_option


NO_DATA_MSG = "아직 등록된 볼링 점수 기록이 없습니다. 아래 **➕ 입력** 메뉴에서 첫 점수를 입력해 보세요!"


# ═════════════════════════ 페이지: 홈 (지표 + 그래프) ═════════════════════════
if page == "home":
    if base_df.empty:
        st.info(NO_DATA_MSG)
        with st.expander("⚙️ 설정"):
            settings_box()
    else:
        df, df_alley, df_view, stats_df, period_option, sel_period, alley_option = filter_bar()
        if df_view.empty:
            st.warning("선택한 기간과 볼링장에 해당하는 기록이 없어요.")
        else:
            overall = df_view['Score'].mean()
            recent10 = df_view['Score'].tail(10).mean()
            recent30 = df_view['Score'].tail(30).mean()
            std = df_view['Score'].std()
            ac = df_view['AllCover'].dropna()
            metric_grid([
                ("총 게임 수", f"{len(df_view)} 게임", None, None),
                ("에버리지", f"{overall:.1f} 점", None, None),
                ("최고 점수", f"{df_view['Score'].max()} 점", None, None),
                ("최저 점수", f"{df_view['Score'].min()} 점", None, None),
                ("최근 10게임 평균", f"{recent10:.1f} 점", recent10 - overall, None),
                ("최근 30게임 평균", f"{recent30:.1f} 점", recent30 - overall, None),
                ("200점 이상 비율", f"{(df_view['Score'] >= 200).mean() * 100:.1f} %", None, None),
                ("표준편차 (기복)", f"{std:.1f}" if pd.notna(std) else "-", None, None),
                ("올커버 비율", f"{ac.mean() * 100:.1f} %" if len(ac) else "-", None,
                 f"{int(ac.sum())}/{len(ac)}게임 기록 기준" if len(ac) else "기록 없음"),
            ])
            st.divider()
            _tg = getattr(st, "toggle", st.checkbox)   # 구버전은 체크박스
            if _tg("📈 그래프 보기", value=False, key="show_graphs"):

                fig_p = go.Figure()
                fig_p.add_trace(go.Scatter(
                    x=stats_df['Period'], y=stats_df['에버리지'],
                    mode='lines+markers+text', name='기간 평균',
                    text=stats_df['에버리지'], textposition='top center',
                    line=dict(color='#1f77b4', width=3)
                ))
                fig_p.add_trace(go.Bar(
                    x=stats_df['Period'], y=stats_df['게임수'],
                    name='게임 수', yaxis='y2', opacity=0.2, marker_color='gray'
                ))
                fig_p.update_layout(
                    title=f"{period_option} 에버리지 추이" + ("" if alley_option == ALL_ALLEYS else f" · {alley_option}"),
                    xaxis=dict(title="", type='category'),
                    yaxis=dict(title="에버리지", range=[0, 310]),
                    yaxis2=dict(title="게임 수", overlaying='y', side='right', showgrid=False),
                    hovermode="x unified", legend=dict(orientation="h", y=-0.25)
                )
                show_chart(fig_p)

                v_avg = df_view['Score'].mean()
                fig_h = px.histogram(df_view, x='Score', labels={'Score': '점수'},
                                     title="점수 분포" + ("" if sel_period == ALL_PERIODS else f" · {sel_period}"))
                fig_h.update_traces(xbins=dict(start=0, end=310, size=10))
                fig_h.add_vline(x=v_avg, line_dash="dash", annotation_text=f"평균 {v_avg:.1f}")
                fig_h.update_layout(bargap=0.05, xaxis=dict(range=[0, 310]), yaxis_title="게임 수")
                show_chart(fig_h)

                if alley_option == ALL_ALLEYS and df['Alley'].nunique() > 1:
                    alley_stats = summarize(df, 'Alley').sort_values('게임수', ascending=False).reset_index(drop=True)
                    fig_a = px.bar(alley_stats, x='Alley', y='에버리지', text='에버리지',
                                   hover_data=['게임수', '최고점수'], title="볼링장별 에버리지")
                    fig_a.update_layout(xaxis_title="", yaxis=dict(title="에버리지", range=[0, 310]))
                    show_chart(fig_a)

                go_df = df_view.assign(순서=df_view['GameNo'].clip(upper=8))
                order = go_df.groupby('순서').agg(게임수=('Score', 'count'), 에버리지=('Score', 'mean'),
                                                 최고점수=('Score', 'max'), **{'200+비율(%)': ('Score', lambda x: (x >= 200).mean() * 100)})
                order = order.round(1).reset_index()
                order['게임'] = order['순서'].map(lambda k: "8게임 이후" if k >= 8 else f"{k}게임째")
                fig_o = px.bar(order, x='게임', y='에버리지', text='에버리지', hover_data=['게임수', '최고점수'],
                               title="같은 날 게임 순서별 에버리지")
                fig_o.add_hline(y=v_avg, line_dash="dash", annotation_text=f"평균 {v_avg:.1f}")
                fig_o.update_layout(xaxis_title="", yaxis=dict(title="에버리지", range=[0, 310]))
                show_chart(fig_o)
                stretch(st.dataframe, order[['게임', '게임수', '에버리지', '최고점수', '200+비율(%)']], hide_index=True)
                st.caption("같은 날 입력한 순서대로 1게임째, 2게임째…로 셉니다. 게임 수가 적은 순서는 참고만 하세요.")


# ═════════════════════════ 페이지: 입력 ═════════════════════════
elif page == "input":
    st.subheader("📸 점수표 사진으로 입력")
    _gk = str(st.secrets.get("GEMINI_API_KEY", "")).strip()
    if not _gk:
        st.info("Streamlit Secrets에 `GEMINI_API_KEY` 를 넣으면 사용할 수 있어요. (Google AI Studio에서 무료 발급)")
    elif not _gk.isascii() or len(_gk) < 20:
        st.error("Secrets의 `GEMINI_API_KEY` 값이 올바른 키가 아니에요. Google AI Studio에서 발급받은 "
                 "영문·숫자 키(보통 AIza… 로 시작)를 따옴표 안에 그대로 붙여 넣어 주세요.")
    else:
        # (v6) 아이폰에서 사진을 고르는 동안 서버 연결이 끊기면, 다시 연결될 때 새 세션이 시작되면서
        #      st.file_uploader 가 서버에 맡긴 사진을 잃어버린다 (첫 번째 업로드가 사라지는 원인).
        #      → 휴대폰 안에서 사진을 줄여 '위젯 값'으로 보내는 전용 버튼(photo_picker)을 쓴다.
        #        위젯 값은 다시 연결되면 새 세션에도 그대로 다시 전달되므로 사라지지 않는다.
        n_up = st.session_state.get('ocr_up_n', 0)
        kept = st.session_state.setdefault("ocr_files", {})   # md5 → _Photo (받은 사진 보관함)
        incoming = []                                          # [(이름, 형식, bytes, 촬영일 or None)]
        if photo_picker is not None:
            picked = photo_picker(key=f"ocr_pick_{n_up}", default=None, ack=st.session_state.get("ocr_ack"))
            new_batch = bool(picked) and picked.get("sent") != st.session_state.get("ocr_ack")
            for it in (((picked or {}).get("photos") or []) if new_batch else []):
                try:
                    incoming.append((it.get("name") or "photo.jpg", "image/jpeg",
                                     base64.b64decode(it.get("data") or ""), _exif_text_to_dt(it.get("date"))))
                except Exception:
                    pass
            with st.expander("PC에서 파일로 올리기 (위 버튼이 안 될 때)"):
                photos = st.file_uploader("점수표 사진 (여러 장 가능)", type=["jpg", "jpeg", "png", "webp", "heic", "heif"],
                                          accept_multiple_files=True, key=f"ocr_up_{n_up}")
        else:   # photo_picker 폴더가 없으면 예전 업로드 칸만 사용
            photos = st.file_uploader("점수표 사진 (여러 장 가능)", type=["jpg", "jpeg", "png", "webp", "heic", "heif"],
                                      accept_multiple_files=True, key=f"ocr_up_{n_up}")
        for f in photos or []:
            incoming.append((f.name, f.type, f.getvalue(), None))
        st.caption(f"사진을 고르면 바로 읽어요. '{' / '.join(MY_NAMES)}' 이름 줄만 읽고 (혼자 친 게임은 이름이 달라도 인식), "
                   "날짜는 사진 촬영일(없으면 오늘)로 채워져요.")

        added = False
        for name, typ, data, taken in incoming:
            h = _md5(data)
            if data and h not in kept:
                kept[h] = _Photo(name, typ, data, taken)
                added = True
        if added:
            with st.spinner(f"Gemini가 사진 {len(kept)}장을 읽는 중..."):
                st.session_state["ocr_df"], st.session_state["ocr_notes"] = read_score_photos(list(kept.values()))
            st.session_state["ocr_ver"] = st.session_state.get("ocr_ver", 0) + 1
        if photo_picker is not None and new_batch:
            st.session_state["ocr_ack"] = picked.get("sent")   # 버튼에 '받았음'을 알려 다시 보내기를 멈춤
            st.rerun()
        if kept:
            st.caption("📷 받은 사진: " + ", ".join(p.name for p in kept.values()))

        ocr_df = st.session_state.get("ocr_df")
        if ocr_df is not None:
            for n in st.session_state.get("ocr_notes", []):
                st.warning(n)
            if ocr_df.empty:
                st.error("읽어 온 게임이 없어요. 점수판이 잘 보이게 다시 찍어 주세요.")
            else:
                st.caption("숫자가 틀렸으면 표에서 바로 고친 뒤 저장하세요. ✔ 표시는 프레임 기호로 계산한 점수와 화면 점수가 같다는 뜻이에요.")
                ocr_edit = st.data_editor(
                    ocr_df, hide_index=True, key=f"ocr_editor_{st.session_state.get('ocr_ver', 0)}",
                    disabled=["이름", "확인"],
                    column_config={
                        "저장": st.column_config.CheckboxColumn("저장", width="small"),
                        "날짜": st.column_config.DateColumn("날짜", format="YYYY-MM-DD", required=True),
                        "점수": st.column_config.NumberColumn("점수", min_value=0, max_value=300, step=1),
                        "올커버": st.column_config.SelectboxColumn("올커버", options=["O", "X"]),
                    })
                o_alley = st.text_input("볼링장", value=LAST_ALLEY, key="ocr_alley")
                o_ball = st.selectbox("사용한 볼", BALL_CHOICES, index=LAST_BALL_IDX, key="ocr_ball")
                c_save, c_cancel = st.columns(2)
                if c_save.button("💾 선택한 게임 저장", type="primary"):
                    pick = ocr_edit[ocr_edit["저장"] & ocr_edit["점수"].notna()]
                    if pick.empty:
                        st.error("저장할 게임을 체크해 주세요.")
                    else:
                        new_rows = pd.DataFrame({
                            'Date': pd.to_datetime(pick["날짜"]).values,
                            'Alley': o_alley.strip() or DEFAULT_ALLEY,
                            'Score': pick["점수"].astype(int).values,
                            'Ball': "" if o_ball == NO_BALL else o_ball,
                            'AllCover': pick["올커버"].map({"O": 1, "X": 0}).values,
                            'Frames': pick["프레임"].fillna("").astype(str).str.strip().values,
                        })
                        merged = new_rows if base_df.empty else pd.concat([base_df, new_rows], ignore_index=True)
                        merged = merged.sort_values(by='Date', kind='stable').reset_index(drop=True)
                        if save_csv_to_github(merged, DATA_FILE, file_sha, "점수표 사진으로 볼링 점수 추가"):
                            for k in ("ocr_df", "ocr_notes", "ocr_files"):
                                st.session_state.pop(k, None)
                            st.session_state["ocr_up_n"] = st.session_state.get("ocr_up_n", 0) + 1
                            flash(f"사진에서 {len(new_rows)}게임 저장 완료!")
                            st.rerun()
                if c_cancel.button("취소"):
                    for k in ("ocr_df", "ocr_notes", "ocr_files"):
                        st.session_state.pop(k, None)
                    st.session_state["ocr_up_n"] = st.session_state.get("ocr_up_n", 0) + 1
                    st.rerun()

    st.divider()
    st.subheader("✍️ 직접 입력")
    with st.form("record_form", clear_on_submit=True):
        input_date = st.date_input("날짜", datetime.today())
        input_alley = st.text_input("볼링장 이름", value=LAST_ALLEY)
        input_ball = st.selectbox("사용한 볼", BALL_CHOICES, index=LAST_BALL_IDX)
        input_scores = st.text_input("점수 (쉼표/공백으로 구분)", placeholder="예: 180, 205, 190")
        input_allcover = st.multiselect(
            "🎯 올커버였던 게임 (입력한 점수의 순서대로 번호 선택)", options=list(range(1, 13)),
            format_func=lambda i: f"{i}게임", placeholder="없으면 비워 두세요",
            help="올커버 = 오픈 프레임 없이 모든 프레임을 스트라이크 또는 스페어로 처리한 게임")
        submitted = st.form_submit_button("기록 저장", type="primary")

        if submitted:
            tokens = [t for t in re.split(r"[,\s]+", input_scores.strip()) if t]
            scores = [int(t) for t in tokens if is_valid_score(t)]
            rejected = [t for t in tokens if not is_valid_score(t)]
            if not scores:
                st.error("0~300 사이의 올바른 점수를 입력해 주세요." + (f" (제외된 값: {', '.join(rejected)})" if rejected else ""))
            elif input_allcover and max(input_allcover) > len(scores):
                st.error(f"올커버 게임 번호({max(input_allcover)}게임)가 입력한 점수 개수({len(scores)}게임)보다 큽니다.")
            elif input_allcover and rejected:
                st.error(f"올바르지 않은 점수({', '.join(rejected)})가 섞여 있어 올커버 번호가 어긋날 수 있어요. 점수를 먼저 고쳐 주세요.")
            else:
                alley_name = input_alley.strip() or DEFAULT_ALLEY
                new_rows = pd.DataFrame({
                    'Date': [pd.to_datetime(input_date)] * len(scores),
                    'Alley': [alley_name] * len(scores),
                    'Score': scores,
                    'Ball': [("" if input_ball == NO_BALL else input_ball)] * len(scores),
                    'AllCover': [1 if (i + 1) in input_allcover else 0 for i in range(len(scores))],
                    'Frames': [""] * len(scores),
                })
                merged = new_rows if base_df.empty else pd.concat([base_df, new_rows], ignore_index=True)
                merged = merged.sort_values(by='Date', kind='stable').reset_index(drop=True)
                if save_csv_to_github(merged, DATA_FILE, file_sha, "새 볼링 점수 추가"):
                    msg = f"{len(scores)}게임 저장 완료!"
                    if rejected:
                        msg += f" (제외된 값: {', '.join(rejected)})"
                    flash(msg, "⚠️" if rejected else "✅")
                    st.rerun()


# ═════════════════════════ 페이지: 기록 조회·수정 ═════════════════════════
elif page == "records":
    if base_df.empty:
        st.info(NO_DATA_MSG)
    else:
        df, df_alley, df_view, stats_df, period_option, sel_period, alley_option = filter_bar()
        st.subheader(f"📊 {period_option} 요약 통계" + ("" if alley_option == ALL_ALLEYS else f" · {alley_option}"))
        stretch(st.dataframe, stats_df.iloc[::-1], hide_index=True)
        if alley_option == ALL_ALLEYS and df['Alley'].nunique() > 1:
            st.caption("🏢 볼링장별 통계")
            stretch(st.dataframe, summarize(df, 'Alley').sort_values('게임수', ascending=False), hide_index=True)

        st.divider()
        st.subheader("✏️ 전체 기록 수정 및 삭제")
        st.caption("💡 표의 날짜, 볼링장, 점수, 사용 볼, 올커버(O/X)를 눌러 수정하거나, 맨 왼쪽 체크박스로 행을 선택해 삭제한 뒤 아래 **'변경사항 저장하기'** 버튼을 눌러주세요.")

        edit_src = base_df if alley_option == ALL_ALLEYS else base_df[base_df['Alley'] == alley_option]
        if alley_option != ALL_ALLEYS:
            st.caption(f"현재 '{alley_option}' 기록만 보여요. 다른 볼링장 기록은 저장해도 그대로 유지됩니다.")
        edit_df = edit_src.sort_values(by='Date', ascending=False, kind='stable').reset_index(drop=True)
        edit_df['Date'] = edit_df['Date'].dt.date
        edit_df['AllCover'] = edit_df['AllCover'].map({1.0: "O", 0.0: "X"})  # 빈칸 = 미기록

        used_balls = set(edit_df['Ball']) - {''}
        ball_options = [""] + sorted(set(ball_names) | used_balls)

        col_cfg = {
            "Date": st.column_config.DateColumn("날짜", format="YYYY-MM-DD", required=True),
            "Alley": st.column_config.TextColumn("볼링장", default=DEFAULT_ALLEY, required=True),
            "Score": st.column_config.NumberColumn("점수", min_value=0, max_value=300, step=1, required=True),
            "Ball": st.column_config.SelectboxColumn("사용 볼", options=ball_options, required=False),
            "Frames": st.column_config.TextColumn("프레임", help="프레임별 기호 (사진 입력 시 자동 저장)"),
            "AllCover": st.column_config.SelectboxColumn("올커버", options=["O", "X"], required=False,
                                                         help="O = 올커버, X = 아님, 빈칸 = 기록 안 함"),
        }
        edited_df = stretch(st.data_editor, edit_df, num_rows="dynamic", column_config=col_cfg, key=f"editor_{alley_option}")

        if st.button("💾 변경사항 저장하기", type="primary", key="save_scores"):
            cleaned = edited_df.dropna(subset=['Date', 'Alley', 'Score']).copy()
            cleaned['Date'] = pd.to_datetime(cleaned['Date'])
            cleaned['Score'] = cleaned['Score'].astype(int)
            cleaned['Ball'] = cleaned['Ball'].fillna('').astype(str)
            cleaned['AllCover'] = cleaned['AllCover'].map({"O": 1, "X": 0})
            cleaned['Frames'] = cleaned['Frames'].fillna('').astype(str)
            if alley_option != ALL_ALLEYS:
                cleaned = pd.concat([base_df[base_df['Alley'] != alley_option], cleaned], ignore_index=True)
            cleaned = cleaned.sort_values(by='Date', kind='stable').reset_index(drop=True)
            if save_csv_to_github(cleaned, DATA_FILE, file_sha, "볼링 기록 수정/삭제 반영"):
                flash("수정된 기록이 저장되었습니다!")
                st.rerun()


# ═════════════════════════ 페이지: 분석 (프레임 기록 기반) ═════════════════════════
def frame_table(frame_df):
    """Frames 문자열이 있는 게임 → 프레임 단위 표 (게임 id, 프레임 번호, 1구, 2구, 스트라이크/스페어/오픈)."""
    recs = []
    for gid, (date, fr_txt, ball) in enumerate(zip(frame_df['Date'], frame_df['Frames'], frame_df['Ball'])):
        toks = [("" if t == "·" else t) for t in str(fr_txt).split()]
        fr = _frame_rolls(toks)
        if fr is None:
            continue
        for i, f in enumerate(fr):
            first = f[0]
            second = f[1] if len(f) > 1 else None
            strike = first == 10
            spare = (not strike) and second is not None and first + second == 10
            recs.append({"game": gid, "date": date, "ball": ball or "(미선택)", "frame": i + 1, "first": first, "second": second,
                         "x_cnt": toks[i].upper().count("X"),   # 10프레임은 보너스 투구의 X까지 셈
                         "strike": strike, "spare": spare, "open": not strike and not spare})
    return pd.DataFrame(recs)


if page == "analysis":
    if base_df.empty:
        st.info(NO_DATA_MSG)
    else:
        df, df_alley, df_view, stats_df, period_option, sel_period, alley_option = filter_bar()
        has_fr = df_view[df_view['Frames'].str.strip() != ''] if not df_view.empty else df_view
        ft = frame_table(has_fr) if not has_fr.empty else pd.DataFrame()
        if ft.empty:
            st.info("프레임 기록이 있는 게임이 없어요. **➕ 입력** 메뉴의 **📸 점수표 사진으로 입력**으로 저장한 게임부터 분석됩니다.")
        else:
            ALL_BALLS = "전체 볼"
            ball_opts = ft.groupby('ball')['game'].nunique().sort_values(ascending=False)
            if st.session_state.get("an_ball", ALL_BALLS) not in [ALL_BALLS] + ball_opts.index.tolist():
                st.session_state.pop("an_ball", None)
            ball_sel = st.selectbox("🎳 볼", [ALL_BALLS] + ball_opts.index.tolist(), key="an_ball",
                                    format_func=lambda b: b if b == ALL_BALLS else f"{b} ({ball_opts[b]}게임)")
            ft_all_balls = ft
            if ball_sel != ALL_BALLS:
                ft = ft[ft['ball'] == ball_sel]
            n_all = ft['game'].nunique()
            rng = st.radio("분석 범위", ["전체", "최근 10게임", "최근 30게임"], horizontal=True, key="an_range")
            if rng != "전체":
                keep = sorted(ft['game'].unique())[-int(rng.split()[1].replace("게임", "")):]
                ft = ft[ft['game'].isin(keep)]
            n = ft['game'].nunique()

            opp = ft[~ft['strike']]                                   # 스페어 기회
            single = opp[opp['first'] == 9]                            # 1구 9핀 → 남은 핀 1개
            multi = opp[opp['first'] < 9]
            st_frames = ft[(ft['frame'] <= 9) & ft['strike']]
            nxt = ft.set_index(['game', 'frame'])['strike']
            doubles = [nxt.get((g, f + 1), False) for g, f in zip(st_frames['game'], st_frames['frame'])]
            pct = lambda x: f"{x * 100:.1f} %" if pd.notna(x) else "-"

            metric_grid([
                ("분석한 게임", f"{n} 게임", None, f"프레임 기록 {n_all}게임 중" if n != n_all else None),
                ("1구 평균 핀 수", f"{ft['first'].mean():.2f} 개", None, None),
                ("스트라이크율", pct(ft['x_cnt'].sum() / (12 * n)), None, f"게임당 {ft['x_cnt'].sum() / n:.1f}개 / 12구"),
                ("스페어 처리율", pct(opp['spare'].mean()) if len(opp) else "-", None, f"게임당 {ft['spare'].sum() / n:.1f}개"),
                ("오픈 프레임율", pct(ft['open'].mean()), None, f"게임당 {ft['open'].sum() / n:.1f}개"),
                ("더블 성공률", pct(np.mean(doubles)) if doubles else "-", None, "스트라이크 다음 프레임도 X"),
                ("1핀 스페어 처리율", pct(single['spare'].mean()) if len(single) else "-", None, f"{int(single['spare'].sum())}/{len(single)}"),
                ("2핀↑ 스페어 처리율", pct(multi['spare'].mean()) if len(multi) else "-", None, f"{int(multi['spare'].sum())}/{len(multi)}"),
            ])
            st.caption("스트라이크율 = 전체 스트라이크 수 ÷ (게임 수 × 12구). 10프레임 보너스 투구의 스트라이크도 포함해요. "
                       "오픈율은 프레임(1~10) 기준, 스페어 처리율은 1구에 스트라이크가 아닌 프레임 기준이에요. "
                       "'1핀'은 1구에 9개를 쓰러뜨린 경우예요.")

            st.divider()
            by_f = ft.groupby('frame').agg(strike=('strike', 'mean'), spare=('spare', 'mean'), open=('open', 'mean')) * 100
            fig_f = go.Figure()
            for col, name, color in [('strike', '스트라이크', '#1f77b4'), ('spare', '스페어', '#2ca02c'), ('open', '오픈', '#d62728')]:
                fig_f.add_trace(go.Bar(x=by_f.index, y=by_f[col].round(1), name=name, marker_color=color))
            fig_f.update_layout(title="프레임별 결과 비율 (%)", barmode='stack', xaxis=dict(title="프레임", dtick=1),
                                yaxis=dict(title="%", range=[0, 100]), legend=dict(orientation="h", y=-0.25))
            show_chart(fig_f)

            dist = ft['first'].value_counts().reindex(range(11), fill_value=0)
            fig_d = px.bar(x=dist.index, y=dist.values, labels={'x': '1구 핀 수', 'y': '프레임 수'}, title="1구 핀 수 분포")
            fig_d.update_layout(xaxis=dict(dtick=1))
            show_chart(fig_d)

            leave = opp.assign(남은핀=10 - opp['first']).groupby('남은핀').agg(기회=('spare', 'size'), 처리=('spare', 'sum'))
            leave['처리율(%)'] = (leave['처리'] / leave['기회'] * 100).round(1)
            st.caption("🎳 1구 후 남은 핀 수별 스페어 처리")
            stretch(st.dataframe, leave.reset_index(), hide_index=True)

            if ball_sel == ALL_BALLS and ft_all_balls['ball'].nunique() > 1:
                def _ball_row(x):
                    o = x[~x['strike']]
                    return pd.Series({'게임수': x['game'].nunique(),
                                      '스트라이크율(%)': x['x_cnt'].sum() / (12 * x['game'].nunique()) * 100,
                                      '스페어 처리율(%)': o['spare'].mean() * 100 if len(o) else np.nan,
                                      '오픈율(%)': x['open'].mean() * 100,
                                      '1구 평균': x['first'].mean()})
                bt = ft_all_balls.groupby('ball')[ft_all_balls.columns.tolist()].apply(_ball_row).round(1)
                bt['게임수'] = bt['게임수'].astype(int)
                st.caption("🎳 볼별 비교 (분석 범위와 관계없이 전체 기간)")
                stretch(st.dataframe, bt.sort_values('게임수', ascending=False).reset_index().rename(columns={'ball': '볼'}), hide_index=True)

            g = ft.groupby('game').agg(날짜=('date', 'first'), 스트라이크=('strike', 'sum'), 스페어=('spare', 'sum'), 오픈=('open', 'sum'))
            g['날짜'] = pd.to_datetime(g['날짜']).dt.strftime('%Y-%m-%d')
            st.caption("📋 게임별 스트라이크 / 스페어 / 오픈 수 (최근 게임이 위)")
            stretch(st.dataframe, g.iloc[::-1].reset_index(drop=True), hide_index=True)


# ═════════════════════════ 페이지: 레슨 일지 ═════════════════════════
elif page == "lesson":
    with st.form("lesson_form", clear_on_submit=True):
        col_l1, col_l2 = st.columns([1, 3])
        with col_l1:
            lesson_date = st.date_input("레슨/연습 날짜", datetime.today())
        with col_l2:
            lesson_title = st.text_input("핵심 주제", placeholder="예: 푸시 타이밍 교정, 릴리스 시 손목 각도 유지")
        lesson_content = st.text_area("레슨 내용 및 후기 (자유롭게 여러 줄 입력)", height=130, placeholder="레슨에서 배운 내용이나 연습 시 느낀 점을 자유롭게 적어보세요.")

        if st.form_submit_button("레슨 후기 등록", type="primary"):
            if lesson_content.strip() == "" and lesson_title.strip() == "":
                st.warning("주제나 내용을 입력해 주세요.")
            else:
                new_df = add_row(lesson_df, {
                    '날짜': lesson_date,
                    '주제': lesson_title.strip(),
                    '내용': lesson_content.strip()
                }, prepend=True)
                if save_csv_to_github(new_df, LESSON_FILE, lesson_sha, "레슨 후기 추가"):
                    flash("레슨 후기가 저장되었습니다!")
                    st.rerun()

    st.divider()
    st.caption("💡 아래 표에서 내용을 눌러 직접 수정하거나 행을 삭제한 뒤 **'레슨 후기 변경사항 저장'**을 누르세요.")
    edited_lesson_df = stretch(
        st.data_editor,
        lesson_df,
        num_rows="dynamic",
        column_config={
            "날짜": st.column_config.DateColumn("날짜", format="YYYY-MM-DD", width="small"),
            "주제": st.column_config.TextColumn("핵심 주제", width="medium"),
            "내용": st.column_config.TextColumn("상세 내용 및 후기", width="large")
        },
        key="lesson_editor"
    )
    if st.button("💾 레슨 후기 변경사항 저장", key="save_lessons"):
        cleaned_lesson = edited_lesson_df.dropna(how='all').reset_index(drop=True)
        if save_csv_to_github(cleaned_lesson, LESSON_FILE, lesson_sha, "레슨 후기 수정"):
            flash("레슨 후기 변경사항이 저장되었습니다!")
            st.rerun()


# ═════════════════════════ 페이지: 볼링공 ═════════════════════════
elif page == "ball":
    with st.expander("➕ 새 볼링공 등록"):
        with st.form("ball_form", clear_on_submit=True):
            b_col1, b_col2, b_col3 = st.columns(3)
            with b_col1:
                b_maker = st.text_input("제조사", placeholder="예: 스톰(Storm), 트랙(Track)")
                b_cover = st.text_input("커버스톡", placeholder="예: R2S, QR-11, HK22")
                b_rg = st.number_input("RG", value=None, min_value=0.0, max_value=5.0, step=0.001, format="%.3f", placeholder="예: 2.48")
            with b_col2:
                b_name = st.text_input("품명", placeholder="예: 넥스트 팩터, 파라곤 레드")
                b_type = st.text_input("TYPE", placeholder="예: Hybrid, Pearl, Solid, Urethane")
                b_diff = st.number_input("DIFF", value=None, min_value=0.0, max_value=1.0, step=0.001, format="%.3f", placeholder="예: 0.052")
            with b_col3:
                b_core = st.text_input("코어", placeholder="예: 비대칭(Asym) / 대칭(Sym)")
                b_finish = st.text_input("마감 (Surface)", placeholder="예: 1500-grit Polished, 2000 Abralon")
                b_asy = st.number_input("ASY (Mass Bias)", value=None, min_value=0.0, max_value=1.0, step=0.001, format="%.3f", placeholder="예: 0.017 (대칭은 비워 두기)")

            b_memo = st.text_area("특징 및 메모 (레이아웃, 볼 모션, 사용 후기 등 여러 줄 입력 가능)", height=90, placeholder="예: 50 x 4.5 x 40 지공, 백엔드에서 날카롭게 꺾임")

            if st.form_submit_button("볼링공 정보 등록", type="primary"):
                if b_name.strip() == "":
                    st.warning("볼링공 품명을 입력해 주세요.")
                else:
                    new_df = add_row(ball_df, {
                        '제조사': b_maker.strip(),
                        '품명': b_name.strip(),
                        '코어': b_core.strip(),
                        '커버스톡': b_cover.strip(),
                        'TYPE': b_type.strip(),
                        '마감': b_finish.strip(),
                        'RG': b_rg,
                        'DIFF': b_diff,
                        'ASY': b_asy,
                        '메모': b_memo.strip()
                    })
                    if save_csv_to_github(new_df, BALL_FILE, ball_sha, "볼링공 정보 추가"):
                        flash(f"'{b_name}' 볼링공 정보가 등록되었습니다!")
                        st.rerun()

    st.subheader("📊 볼별 사용 통계")
    used = base_df[base_df['Ball'] != ''] if not base_df.empty else base_df
    if not used.empty:
        ball_stats = summarize(used, 'Ball').sort_values('게임수', ascending=False).reset_index(drop=True)
        fig_b = px.bar(ball_stats, x='Ball', y='에버리지', text='에버리지',
                       hover_data=['게임수', '최고점수'], title="볼별 에버리지")
        fig_b.update_layout(xaxis_title="", yaxis=dict(title="에버리지", range=[0, 310]))
        show_chart(fig_b)
        stretch(st.dataframe, ball_stats, hide_index=True)
    else:
        st.caption("점수 기록 입력 시 '사용한 볼'을 선택하면 볼별 에버리지가 표시됩니다.")

    st.divider()
    st.subheader("🎳 볼링공 제원(Spec)")
    st.caption("💡 표의 셀을 눌러 제원을 직접 수정하거나 왼쪽 체크박스로 행을 삭제한 뒤 **'볼링공 정보 변경사항 저장'**을 누르세요. (볼 이름을 바꾸면 기존 기록의 볼 이름과 달라질 수 있어요.)")
    edited_ball_df = stretch(
        st.data_editor,
        ball_df,
        num_rows="dynamic",
        column_config={
            "RG": st.column_config.NumberColumn("RG", format="%.3f", step=0.001),
            "DIFF": st.column_config.NumberColumn("DIFF", format="%.3f", step=0.001),
            "ASY": st.column_config.NumberColumn("ASY", format="%.3f", step=0.001),
        },
        key="ball_editor"
    )
    if st.button("💾 볼링공 정보 변경사항 저장", key="save_balls"):
        cleaned_balls = edited_ball_df.dropna(how='all').reset_index(drop=True)
        if save_csv_to_github(cleaned_balls, BALL_FILE, ball_sha, "볼링공 정보 수정"):
            flash("볼링공 정보 변경사항이 저장되었습니다!")
            st.rerun()
