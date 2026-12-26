"""실시간 탐지 대시보드 — 서버가 남기는 판정 CSV(VOICEGUARD_DUMP_DIR)를 읽어 웹으로 보여준다.

서버(main.py)는 건드리지 않는다. 서버가 1초마다 flush 하는 덤프 CSV 를 읽기만 하므로
탐지·통화 경로에 영향이 없다. 표준 라이브러리만 쓴다(새 패키지 없음, 인터넷 불필요).

  # 서버를 run_test_server.sh 로 띄운 뒤 (덤프가 켜져 있어야 함), server/ 에서
  python tests/dashboard.py                 # http://127.0.0.1:8090
  python tests/dashboard.py --port 8091     # 포트 변경
  # 같은 핫스팟의 다른 기기(태블릿 등)에서는 http://<Mac 주소>:8090

화면에는 가장 최근 통화에서 '목소리가 있는 쪽'(판정 대상)을 보여준다.
왼쪽 '테스트 기록'에서 지난 통화를 최근 순으로 골라 볼 수 있다.
AI 로 판단한 구간(의심 5초, 확정 15초)은 목록에서 눌러 원음(VocalCrypt 이전)을 들을 수 있고,
그래프의 점을 눌러도 그 시각 앞뒤 5초를 재생한다.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import time
import wave
from io import BytesIO
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

HERE = Path(__file__).resolve().parent
DEFAULT_DUMP = (HERE / ".." / ".." / "data" / "live_dump").resolve()
LIVE_SEC = 4.0          # CSV 가 이 시간 안에 갱신됐으면 '통화 중'
MIN_VOICED = 15         # 기록 목록에 넣을 최소 발화(초). 확정 판정에 15초가 필요


def _num(v: str):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


_CACHE: dict[Path, tuple[float, list[dict]]] = {}


def rows_of(p: Path) -> list[dict]:
    """CSV 를 읽되, 바뀌지 않은 파일은 다시 읽지 않는다(기록 목록이 수백 개여도 가볍게)."""
    m = p.stat().st_mtime
    c = _CACHE.get(p)
    if c is None or c[0] != m:
        c = (m, read_rows(p))
        _CACHE[p] = c
    return c[1]


def _groups(dump: Path) -> dict[str, list[Path]]:
    g: dict[str, list[Path]] = {}
    for p in dump.glob("*.csv"):
        parts = p.stem.split("_")
        if len(parts) >= 3:
            g.setdefault(parts[1], []).append(p)
    return g


def pick_role(paths: list[Path]):
    """한 통화의 caller / callee 중 발화가 더 많은 쪽(판정 대상)."""
    best = None
    for p in paths:
        rows = rows_of(p)
        voiced = sum(1 for r in rows if r["voiced"])
        if best is None or voiced > best[2]:
            best = (p, rows, voiced)
    return best


def sessions(dump: Path) -> list[dict]:
    """테스트 기록 목록 (최근 순). 발화가 15초 미만인 통화는 뺀다 — 확정(15초 평균) 판정이 성립하지 않음."""
    out, now = [], time.time()
    for sid, paths in _groups(dump).items():
        p, rows, voiced = pick_role(paths)
        if voiced < MIN_VOICED:
            continue
        states = {r["state"] for r in rows}
        result = next((k for k in ("ai_detected", "ai_suspected", "human") if k in states), "analyzing")
        mtime = max(q.stat().st_mtime for q in paths)
        out.append({
            "id": sid,
            "stamp": min(q.stem.split("_")[0] for q in paths),   # 20261217-112230
            "role": p.stem.split("_")[-1],
            "voiced": voiced,
            "dur": len(rows),
            "result": result,
            "live": now - mtime < LIVE_SEC,
            "mtime": mtime,
        })
    out.sort(key=lambda x: x["mtime"], reverse=True)
    return out


def session_files(dump: Path, sid: str | None):
    """sid 가 없으면 가장 최근에 갱신된 통화."""
    g = _groups(dump)
    if not g:
        return None
    if sid is None or sid not in g:
        sid = max(g, key=lambda k: max(q.stat().st_mtime for q in g[k]))
    return pick_role(g[sid])


def read_rows(p: Path) -> list[dict]:
    out = []
    with open(p, newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            out.append({
                "t": _num(r.get("t_s")),
                "voiced": r.get("voiced") == "True",
                "llr": _num(r.get("llr")),
                "mean5": _num(r.get("mean5")),
                "state": r.get("state") or "analyzing",
                "risk": _num(r.get("risk_level")),
                "ms": _num(r.get("ms")),
                "rms": _num(r.get("rms_dbfs")),
            })
    return out


def events(rows: list[dict]) -> list[dict]:
    """서버 판정이 의심/확정으로 바뀐 순간과 그 근거가 된 구간(발화 5초 / 15초)."""
    out, prev, voiced_t = [], None, []
    for r in rows:
        if r["voiced"] and r["llr"] is not None:
            voiced_t.append((r["t"], r["llr"]))
        st = r["state"]
        if st != prev and st in ("ai_suspected", "ai_detected"):
            n = 15 if st == "ai_detected" else 5
            win = voiced_t[-n:]
            if win:
                vals = [v for _, v in win]
                out.append({"kind": st, "at": r["t"], "start": win[0][0], "end": win[-1][0] + 1,
                            "mean": sum(vals) / len(vals), "max": max(vals)})
        prev = st
    return out


def snapshot(dump: Path, thresh: float, sid: str | None = None, full: bool = False) -> dict:
    s = session_files(dump, sid)
    if s is None:
        return {"status": "none", "dump": str(dump)}
    path, rows, voiced = s
    rows = [dict(r) for r in rows]
    llrs = [r["llr"] for r in rows if r["voiced"] and r["llr"] is not None]
    # 서버(LiveTrack)와 같은 규칙: 발화 청크의 최근 15개 평균
    m15, buf = [], []
    for r in rows:
        if r["voiced"] and r["llr"] is not None:
            buf.append(r["llr"])
            buf = buf[-15:]
        r["mean15"] = sum(buf) / len(buf) if len(buf) >= 15 else None
        m15.append(r["mean15"])
    age = time.time() - path.stat().st_mtime
    last = rows[-1] if rows else None
    ms = [r["ms"] for r in rows[-30:] if r["ms"] is not None and r["voiced"]]
    wav = path.with_suffix(".wav")
    return {
        "status": "live" if age < LIVE_SEC else "ended",
        "file": path.name,
        "wav": wav.name if wav.exists() else None,
        "events": events(rows)[-30:],
        "session": path.stem.split("_")[1] if path.stem.count("_") >= 2 else path.stem,
        "role": path.stem.split("_")[-1],
        "age": round(age, 1),
        "thresh": thresh,
        "voiced": voiced,
        "state": last["state"] if last else "analyzing",
        "risk": last["risk"] if last else None,
        "risk_max": max((r["risk"] for r in rows if r["risk"] is not None), default=None),
        "llr": llrs[-1] if llrs else None,
        "mean5": next((r["mean5"] for r in reversed(rows) if r["mean5"] is not None), None),
        "mean15": next((v for v in reversed(m15) if v is not None), None),
        "ms": sorted(ms)[len(ms) // 2] if ms else None,
        "ai_share": (sum(1 for x in llrs[-60:] if x > thresh) / len(llrs[-60:])) if llrs else None,
        "full": full,
        "rows": [{k: r[k] for k in ("t", "voiced", "llr", "mean5", "mean15", "state")}
                 for r in (rows if full else rows[-180:])],
    }


PAGE = r"""<!DOCTYPE html>
<html lang="ko"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>VoiceGuard 실시간 탐지</title>
<link rel="icon" href="data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24'%3E%3Cpath fill='%2334c759' d='M12 2 4 5v6c0 5 3.4 9.7 8 11 4.6-1.3 8-6 8-11V5l-8-3z'/%3E%3C/svg%3E">
<style>
:root{--bg:#0f0f12;--card:#1a1a1f;--line:#2a2a30;--sub:#8e8e93;--text:#f2f2f7;
--green:#34c759;--orange:#ff9f0a;--red:#ff453a;--blue:#8e8cff}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--text);
font-family:-apple-system,BlinkMacSystemFont,"Apple SD Gothic Neo","Noto Sans KR",sans-serif}
.wrap{max-width:1480px;margin:0 auto;padding:28px 28px 40px}
.layout{display:grid;grid-template-columns:270px 1fr;gap:16px;align-items:start}
.side{position:sticky;top:16px;padding:14px}
.side .head{display:flex;align-items:center;margin:2px 4px 10px}
.side .head b{font-size:15px}
.slist{display:flex;flex-direction:column;gap:6px;max-height:calc(100vh - 120px);overflow:auto}
.srow{padding:10px 12px;border-radius:12px;background:#222228;border:1px solid transparent;cursor:pointer}
.srow:hover{border-color:#3a3a40}.srow.sel{border-color:var(--text)}
.srow .t1{display:flex;align-items:center;gap:8px;font-size:14px;font-weight:600;font-variant-numeric:tabular-nums}
.srow .t2{font-size:12px;color:var(--sub);margin-top:4px;font-variant-numeric:tabular-nums}
.srow .tag{margin-left:auto}
.tag.hum{color:var(--green);background:rgba(52,199,89,.15)}.tag.ana{color:var(--sub);background:#2c2c32}
.btn{border:1px solid var(--line);background:#222228;color:var(--text);border-radius:10px;padding:6px 12px;font-size:13px;cursor:pointer}
.btn.hl{border-color:var(--green);color:var(--green)}
.main{min-width:0}
header{display:flex;align-items:center;gap:12px;margin-bottom:22px}
header h1{font-size:22px;margin:0;font-weight:700}
header .live{margin-left:auto;font-size:13px;color:var(--sub);display:flex;align-items:center;gap:8px}
.dot{width:9px;height:9px;border-radius:50%;background:var(--sub)}
.dot.on{background:var(--green);box-shadow:0 0 0 4px rgba(52,199,89,.18)}
.grid{display:grid;grid-template-columns:1.4fr 1fr 1fr 1fr;gap:14px}
.card{background:var(--card);border:1px solid var(--line);border-radius:16px;padding:18px}
.label{font-size:12px;color:var(--sub);margin-bottom:8px}
.big{font-size:30px;font-weight:700;font-variant-numeric:tabular-nums}
.status{display:flex;flex-direction:column;justify-content:center}
.status .state{font-size:34px;font-weight:800;letter-spacing:-.5px}
.status .desc{font-size:14px;color:var(--sub);margin-top:6px}
.risk{margin-top:14px}
.bar{height:8px;border-radius:4px;background:#2c2c32;overflow:hidden}
.bar>i{display:block;height:100%;width:0;border-radius:4px;transition:width .4s,background .4s}
.chart{margin-top:14px;padding:18px 18px 10px}
.chart .head{display:flex;align-items:baseline;gap:6px 16px;margin-bottom:6px;flex-wrap:wrap}
.chart .head b{font-size:15px}
.legend{display:flex;gap:16px;font-size:12px;color:var(--sub);margin-left:auto}
.seg{display:inline-flex;border:1px solid var(--line);border-radius:9px;overflow:hidden;margin-left:4px}
.seg button{background:transparent;color:var(--sub);border:0;padding:4px 10px;font-size:12px;cursor:pointer}
.seg button.on{background:#2c2c32;color:var(--text)}
.legend span{display:flex;align-items:center;gap:6px;white-space:nowrap}
.sw{width:14px;height:3px;border-radius:2px}
canvas{width:100%;height:360px;display:block;cursor:pointer}
.foot{margin-top:12px;font-size:12px;color:var(--sub);display:flex;gap:18px;flex-wrap:wrap}
.ev{margin-top:14px}
.ev .head{display:flex;align-items:baseline;gap:12px;margin-bottom:10px}
.ev .head b{font-size:15px}
.evlist{display:flex;flex-direction:column;gap:8px;max-height:330px;overflow:auto}
.evrow{display:flex;align-items:center;gap:12px;padding:10px 12px;border-radius:12px;background:#222228;border:1px solid transparent;cursor:pointer}
.evrow:hover{border-color:#3a3a40}.evrow.playing{border-color:var(--text)}
.tag{font-size:12px;font-weight:700;padding:3px 8px;border-radius:8px;white-space:nowrap}
.tag.det{color:var(--red);background:rgba(255,69,58,.15)}.tag.sus{color:var(--orange);background:rgba(255,159,10,.15)}
.evrow .tm{font-variant-numeric:tabular-nums;font-weight:600;min-width:120px}
.evrow .sc{font-size:12px;color:var(--sub);font-variant-numeric:tabular-nums}
.play{margin-left:auto;width:34px;height:34px;border-radius:50%;border:0;background:#2c2c32;color:var(--text);font-size:14px;cursor:pointer;flex:none}
.evrow.playing .play{background:var(--text);color:#000}
.empty{color:var(--sub);font-size:13px;padding:8px 2px}
@keyframes flash{0%{background:#3a3a44}100%{background:#222228}}
.evrow.flash{animation:flash 1.4s ease-out}
.info{display:inline-flex;align-items:center;justify-content:center;width:15px;height:15px;border-radius:50%;
border:1px solid #5a5a62;color:#a0a0a8;font:italic 600 10px Georgia,serif;cursor:help;vertical-align:middle;margin-left:4px;flex:none;user-select:none}
.info:hover,.info:focus{border-color:var(--text);color:var(--text);outline:none}
.itip{position:fixed;z-index:20;max-width:320px;background:#0b0b0e;border:1px solid #3a3a42;border-radius:12px;padding:12px 14px;
font-size:13px;line-height:1.55;color:var(--text);box-shadow:0 8px 24px rgba(0,0,0,.5);display:none}
.itip b{display:block;font-size:13px;margin-bottom:4px}
.itip .k{color:var(--sub)}
.tip{position:fixed;pointer-events:none;background:#000c;border:1px solid var(--line);
border-radius:8px;padding:6px 9px;font-size:12px;display:none;font-variant-numeric:tabular-nums}
@media (max-width:1100px){.layout{grid-template-columns:1fr}.side{position:static}.slist{max-height:240px}}
@media (max-width:860px){.grid{grid-template-columns:1fr 1fr}.status{grid-column:1/-1}}
@media (max-width:560px){.wrap{padding:18px 14px 30px}header{flex-wrap:wrap}header h1{font-size:19px}
header .live{margin-left:0;width:100%}.grid{grid-template-columns:1fr}.legend{margin-left:0;width:100%;flex-wrap:wrap;gap:8px 14px}
.label{white-space:normal}canvas{height:260px}.status .state{font-size:30px}}
</style></head><body>
<div class="wrap">
<header>
  <svg width="26" height="26" viewBox="0 0 24 24"><path fill="#34c759" d="M12 2 4 5v6c0 5 3.4 9.7 8 11 4.6-1.3 8-6 8-11V5l-8-3z"/></svg>
  <h1>VoiceGuard 실시간 AI 음성 탐지</h1>
  <div class="live"><span class="dot" id="dot"></span><span id="liveTxt">대기 중</span>
    <button class="btn" id="liveBtn" style="display:none">실시간 보기</button></div>
</header>
<div class="layout">
<aside class="card side">
  <div class="head"><b>테스트 기록</b>&nbsp;<span class="info" tabindex="0" data-k="sessions" aria-label="설명">i</span><span class="label" style="margin:0 0 0 auto" id="scount"></span></div>
  <div class="slist" id="slist"><div class="empty">기록이 없습니다</div></div>
</aside>
<div class="main">

<div class="grid">
  <div class="card status">
    <div class="label">상대방 목소리 판정 <span class="info" tabindex="0" data-k="verdict" aria-label="설명">i</span></div>
    <div class="state" id="state">대기 중</div>
    <div class="desc" id="desc">통화가 시작되면 1초마다 판정합니다</div>
    <div class="risk"><div class="label" style="display:flex"><span id="riskLab">현재 위험도 (최근 5초)</span>&nbsp;<span class="info" tabindex="0" data-k="risk" aria-label="설명">i</span><span style="margin-left:auto" id="riskTxt">-</span></div>
      <div class="bar"><i id="riskBar"></i></div></div>
  </div>
  <div class="card"><div class="label"><span id="lab15">최근 15초 평균 (확정 기준)</span> <span class="info" tabindex="0" data-k="m15" aria-label="설명">i</span></div><div class="big" id="m15">-</div>
    <div class="label" style="margin-top:12px"><span id="lab5">최근 5초 평균 (의심 기준)</span> <span class="info" tabindex="0" data-k="m5" aria-label="설명">i</span></div><div class="big" style="font-size:22px" id="m5">-</div></div>
  <div class="card"><div class="label">분석한 발화 <span class="info" tabindex="0" data-k="voiced" aria-label="설명">i</span></div><div class="big" id="voiced">-</div>
    <div class="label" style="margin-top:12px">최근 1분 중 AI 쪽 1초 비율 <span class="info" tabindex="0" data-k="share" aria-label="설명">i</span></div><div class="big" style="font-size:22px" id="share">-</div></div>
  <div class="card"><div class="label">1초 음성 처리 시간 (최근 중앙값) <span class="info" tabindex="0" data-k="ms" aria-label="설명">i</span></div><div class="big" id="ms">-</div>
    <div class="label" style="margin-top:12px">판정 기준 <span class="info" tabindex="0" data-k="th" aria-label="설명">i</span></div><div class="big" style="font-size:22px" id="th">-</div></div>
</div>

<div class="card chart">
  <div class="head"><b id="ctitle">AI 점수 (0~100)</b><span class="info" tabindex="0" data-k="chart" aria-label="설명">i</span><span class="label" style="margin:0" id="span">최근 3분</span><button class="btn" id="zoomReset" style="display:none;margin:0">전체 보기</button>
    <span class="seg" id="seg"><button data-m="score">0~100 점수</button><button data-m="llr">LLR</button></span><span class="info" tabindex="0" data-k="mode" aria-label="설명">i</span>
    <div class="legend">
      <span><i class="sw" style="background:#8e8e93;height:8px;width:8px;border-radius:50%"></i>1초 점수</span>
      <span><i class="sw" style="background:#8e8cff"></i>5초 평균</span>
      <span><i class="sw" style="background:#f2f2f7"></i>15초 평균</span>
      <span><i class="sw" style="background:repeating-linear-gradient(90deg,#ff453a 0 4px,transparent 4px 7px)"></i>판정 기준</span>
      <span><i class="sw" style="background:rgba(255,159,10,.45);height:10px;width:12px;border-radius:2px"></i>의심 근거</span>
      <span><i class="sw" style="background:rgba(255,69,58,.6);height:10px;width:12px;border-radius:2px"></i>확정 근거</span>
    </div></div>
  <canvas id="cv"></canvas>
</div>
<div class="card ev">
  <div class="head"><b>AI로 판단한 구간</b><span class="info" tabindex="0" data-k="events" aria-label="설명">i</span><span class="label" style="margin:0">시간 순 · 눌러서 원음 듣기 · 그래프의 색 띠를 누르면 해당 구간으로 이동</span></div>
  <div class="evlist" id="evlist"><div class="empty">아직 없습니다</div></div>
</div>
</div></div>
<audio id="player" preload="none"></audio>
<div class="foot"><span id="file">-</span><span>XLS-R 300M + AASIST <span class="info" tabindex="0" data-k="model" aria-label="설명">i</span> · 5초 평균 &gt; 기준 → 의심 · 15초 평균 &gt; 기준 → 확정</span></div>
</div>
<div class="tip" id="tip"></div>
<div class="itip" id="itip" role="tooltip"></div>
<script>
const C={green:"#34c759",orange:"#ff9f0a",red:"#ff453a",blue:"#8e8cff",sub:"#8e8e93",text:"#f2f2f7",line:"#2a2a30"};
const ST={idle:["대기 중","통화가 시작되면 1초마다 판정합니다",C.sub],
 analyzing:["분석 중","발화 5초가 쌓이면 판정을 시작합니다",C.blue],
 human:["사람 목소리","AI 생성 음성의 흔적이 보이지 않습니다",C.green],
 ai_suspected:["AI 음성 의심","최근 5초 평균이 기준을 넘었습니다",C.orange],
 ai_detected:["AI 음성 확정","15초 평균이 기준을 넘었습니다. 확정은 통화가 끝날 때까지 유지됩니다",C.red]};
const $=id=>document.getElementById(id);
const f2=v=>v==null?"-":(v>0?"+":"")+v.toFixed(2);
// 0~100 점수 = 100·sigmoid(LLR − 기준). 기준이 늘 50 이 되고, 판정(평균 LLR > 기준)과 같은 쪽을 가리킨다.
let mode="score";try{mode=localStorage.getItem("vgMode")||"score"}catch(e){}
const TH=()=>last?last.thresh:0;
const sc=v=>v==null?null:100/(1+Math.exp(-(v-TH())));
const fs=v=>v==null?"-":String(Math.round(sc(v)));
const fv=v=>mode==="score"?fs(v):f2(v);
let last=null,playing=null,hover=null,evKey="",zoom=null,drag=null,dragged=false;
const mmss=t=>Math.floor(t/60)+":"+String(Math.floor(t%60)).padStart(2,"0");
const player=document.getElementById("player");
// 재생 버튼: 누르면 재생, 재생 중에 같은 구간을 다시 누르면 정지, 또 누르면 처음부터 재생
function clearPlaying(){playing=null;document.querySelectorAll(".evrow.playing").forEach(x=>{x.classList.remove("playing");const b=x.querySelector(".play");if(b)b.textContent="▶";});}
function stopAudio(){player.pause();player.removeAttribute("src");player.load();clearPlaying();last&&draw(last);}
function play(s,e,el){if(!last||!last.wav)return;s=Math.max(0,s);
  if(playing&&playing.s===s&&playing.e===e){stopAudio();return;}
  clearPlaying();
  if(el){el.classList.add("playing");const b=el.querySelector(".play");if(b)b.textContent="■";}
  playing={s,e};
  if(zoom&&(s<zoom.a||e>zoom.b)){const w=Math.max(zoom.b-zoom.a,e-s+6),c=(s+e)/2;setZoom(c-w/2,c+w/2);}
  player.src="/audio?f="+encodeURIComponent(last.wav)+"&s="+s+"&e="+e+"&_="+Date.now();player.play();draw(last);}
player.addEventListener("ended",()=>{clearPlaying();last&&draw(last);});
let evRows=[];
function renderEvents(d){const ev=(d.events||[]).slice().sort((a,b)=>a.start-b.start||a.at-b.at);const key=JSON.stringify(ev)+d.wav+mode;if(key===evKey)return;evKey=key;hover=null;evRows=[];
  const box=$("evlist");if(!ev.length){box.innerHTML='<div class="empty">'+(d.wav?"아직 없습니다":"원음 파일이 없어 재생할 수 없습니다")+'</div>';return;}
  box.innerHTML="";for(const x of ev){const det=x.kind==="ai_detected";const row=document.createElement("div");row.className="evrow";
    row.innerHTML='<span class="tag '+(det?"det":"sus")+'">'+(det?"확정 근거 15초":"의심 근거 5초")+'</span>'+
     '<span class="tm">'+mmss(x.start)+' – '+mmss(x.end)+'</span><span class="sc">평균 '+fv(x.mean)+' · 최고 '+fv(x.max)+' · '+mmss(x.at)+' 판정</span>'+
     '<button class="play" title="재생">▶</button>';
    if(playing&&playing.s===Math.max(0,x.start)&&playing.e===x.end){row.classList.add("playing");row.querySelector(".play").textContent="■";}
    row.addEventListener("click",()=>play(x.start,x.end,row));
    row.addEventListener("mouseenter",()=>{hover={s:x.start,e:x.end,kind:x.kind};last&&draw(last);});
    row.addEventListener("mouseleave",()=>{hover=null;last&&draw(last);});
    box.appendChild(row);evRows.push({ev:x,row});}
  if(!sel)box.scrollTop=box.scrollHeight;}   // 실시간이면 새 구간(맨 아래)이 보이게
function draw(d){
  const cv=$("cv"),dpr=window.devicePixelRatio||1,W=cv.clientWidth,H=cv.clientHeight;
  cv.width=W*dpr;cv.height=H*dpr;const g=cv.getContext("2d");g.scale(dpr,dpr);g.clearRect(0,0,W,H);
  const L=44,R=12,T=10,B=28,pw=W-L-R,ph=H-T-B;
  const rows=(d&&d.rows)||[];const th=d?d.thresh:0;const S=mode==="score";
  const fmax=rows.length?rows[rows.length-1].t:180,fmin=d&&d.full&&rows.length?rows[0].t:Math.max(0,fmax-180);
  // 확대: zoom={a,b} 이면 그 시간 범위만 그린다 (휠로 확대·축소, 끌어서 이동)
  let tmin=fmin,tmax=fmax;
  if(zoom){tmin=Math.max(fmin,zoom.a);tmax=Math.min(fmax,zoom.b);if(tmax-tmin<5){tmin=fmin;tmax=fmax;zoom=null;}}
  $("zoomReset").style.display=zoom?"inline-block":"none";if(!drag)cv.style.cursor=zoom?"grab":"";
  const tr=v=>v==null?null:(S?100/(1+Math.exp(-(v-th))):v);
  let ymin,ymax,ticks=[],base;
  if(S){ymin=0;ymax=100;ticks=[0,25,50,75,100];base=50;}
  else{const vals=rows.filter(r=>r.llr!=null).map(r=>r.llr);
    ymax=Math.ceil(Math.max(4,th+2,...vals.map(v=>Math.min(v,12)))/2)*2;ymin=Math.floor(Math.min(-8,...vals.map(v=>Math.max(v,-14)))/2)*2;
    for(let v=ymin;v<=ymax;v+=2)ticks.push(v);base=th;}
  const X=t=>L+(t-tmin)/Math.max(1,tmax-tmin)*pw,Y=v=>T+(ymax-Math.max(ymin,Math.min(ymax,v)))/(ymax-ymin)*ph;
  // AI 로 판단한 근거 구간: 의심(주황) 위에 확정(빨강)
  g.save();g.beginPath();g.rect(L,T,pw,ph);g.clip();
  const evs=((d&&d.events)||[]).slice().sort((a,b)=>(a.kind==="ai_detected")-(b.kind==="ai_detected"));
  for(const e of evs){if(e.end<tmin)continue;const a=X(Math.max(tmin,e.start)),b=X(Math.min(tmax+1,e.end));const det=e.kind==="ai_detected";
    g.fillStyle=det?"rgba(255,69,58,.22)":"rgba(255,159,10,.14)";g.fillRect(a,T,Math.max(2,b-a),ph);}
  // 'AI로 판단한 구간' 목록에서 마우스를 올린 구간: 진하게 칠하고 테두리
  if(hover&&hover.e>tmin){const a=X(Math.max(tmin,hover.s)),b=X(Math.min(tmax+1,hover.e));const det=hover.kind==="ai_detected";
    g.fillStyle=det?"rgba(255,69,58,.45)":"rgba(255,159,10,.40)";g.fillRect(a,T,Math.max(3,b-a),ph);
    g.strokeStyle=det?C.red:C.orange;g.lineWidth=2;g.strokeRect(a,T+1,Math.max(3,b-a),ph-2);}
  if(playing&&playing.e>tmin){const a=X(Math.max(tmin,playing.s)),b=X(Math.min(tmax+1,playing.e));
    g.strokeStyle="rgba(242,242,247,.8)";g.lineWidth=1.5;g.strokeRect(a,T+.5,Math.max(2,b-a),ph-1);}
  g.restore();
  g.font="12px -apple-system,sans-serif";g.fillStyle=C.sub;g.strokeStyle=C.line;g.lineWidth=1;
  for(const v of ticks){const y=Math.round(Y(v))+.5;g.beginPath();g.moveTo(L,y);g.lineTo(W-R,y);g.stroke();
    g.textAlign="right";g.textBaseline="middle";g.fillText(S?String(v):(v>0?"+":"")+v,L-8,y);}
  g.textAlign="center";g.textBaseline="top";
  const span=tmax-tmin,step=span>1200?300:span>600?120:span>300?60:span>120?30:span>50?15:span>20?5:2;for(let t=Math.ceil(tmin/step)*step;t<=tmax;t+=step){g.fillText(Math.floor(t/60)+":"+String(Math.round(t%60)).padStart(2,"0"),X(t),H-B+8);}
  g.save();g.setLineDash([5,4]);g.strokeStyle=C.red;g.lineWidth=1.5;g.beginPath();g.moveTo(L,Y(base));g.lineTo(W-R,Y(base));g.stroke();g.restore();
  const rad=span>600?2:span>90?3.2:4.5;
  g.save();g.beginPath();g.rect(L-6,T-6,pw+12,ph+12);g.clip();
  for(const r of rows){if(r.llr==null||r.t<tmin||r.t>tmax)continue;g.beginPath();g.arc(X(r.t),Y(tr(r.llr)),rad,0,7);
    g.fillStyle=r.llr>th?"rgba(255,69,58,.85)":"rgba(142,142,147,.75)";g.fill();}
  const line=(key,col,w)=>{g.strokeStyle=col;g.lineWidth=w;g.lineJoin="round";g.beginPath();let on=false;
    for(const r of rows){if(r[key]==null||r.t<tmin-1||r.t>tmax+1){continue}const x=X(r.t),y=Y(tr(r[key]));on?g.lineTo(x,y):g.moveTo(x,y);on=true}g.stroke();};
  line("mean5",C.blue,2);line("mean15",C.text,2.5);
  g.restore();
  {const lab=S?"AI 쪽 ↑  판정 기준 50":"AI 쪽 ↑  판정 기준";g.font="11px -apple-system,sans-serif";const tw=g.measureText(lab).width;
   g.fillStyle="#1a1a1f";g.fillRect(W-R-tw-8,Y(base)-18,tw+8,15);
   g.fillStyle=C.red;g.textAlign="right";g.textBaseline="bottom";g.fillText(lab,W-R-4,Y(base)-4);}
  cv._geo={rows,X,Y,tmin,tmax,fmin,fmax,L,pw};
}
function render(d){
  last=d;const live=d.status==="live";
  $("dot").className="dot"+(live?" on":"");
  if(sel){$("liveTxt").textContent="기록 보기 · "+stampTxt(curStamp());}
  else $("liveTxt").textContent=d.status==="none"?"기록 없음 (덤프 폴더 확인)":live?"통화 중 · 실시간":"통화 종료 · 마지막 통화";
  $("ctitle").textContent=mode==="score"?"AI 점수 (0~100)":"판정 점수 (LLR)";
  $("span").textContent=(zoom?"확대 "+mmss(zoom.a)+" – "+mmss(zoom.b):d.full?"통화 전체 "+mmss(d.rows.length?d.rows[d.rows.length-1].t:0):"최근 3분")+(mode==="score"?" · 50보다 크면 AI 쪽":" · 0보다 크면 AI 쪽");
  document.querySelectorAll("#seg button").forEach(b=>b.className=b.dataset.m===mode?"on":"");
  const key=d.status==="none"?"idle":d.state;const s=ST[key]||ST.analyzing;
  $("state").textContent=s[0];$("state").style.color=s[2];
  let desc=s[1];
  if(sel&&d.events){const det=d.events.find(e=>e.kind==="ai_detected");const ns=d.events.filter(e=>e.kind==="ai_suspected").length;
    desc=det?(mmss(det.at)+"에 AI 음성으로 확정된 통화입니다"):ns?("의심 "+ns+"번 · 확정 없음"):desc;}
  $("desc").textContent=desc;
  const w=sel?"마지막":"최근",u=mode==="score"?"AI 점수":"평균 LLR";
  $("lab15").textContent=w+" 15초 "+u+" · 확정 기준";
  $("lab5").textContent=w+" 5초 "+u+" · 의심 기준";
  // 위험도: 실시간이면 '지금(최근 5초)' 값 + 통화 중 최고, 기록 보기면 통화 중 최고
  const rk=sel?d.risk_max:d.risk;
  $("riskLab").textContent=sel?"통화 중 최고 위험도":"현재 위험도 (최근 5초)";
  $("riskTxt").textContent=rk==null?"-":rk+" / 10"+(!sel&&d.risk_max!=null&&d.risk_max>rk?"  · 최고 "+d.risk_max:"");
  $("riskBar").style.width=(rk==null?0:rk*10)+"%";
  // 위험도 = 10·sigmoid(5초 평균 − 기준) → 5 이하면 사람 쪽, 6 이상이면 의심 수준. 빨강은 확정된 통화에만.
  $("riskBar").style.background=rk==null?C.sub:d.state==="ai_detected"?C.red:rk>5?C.orange:C.green;
  const unit=mode==="score"?" / 100":"";
  $("m15").textContent=d.mean15==null?"-":fv(d.mean15)+unit;$("m15").style.color=d.mean15!=null&&d.mean15>d.thresh?C.red:C.green;
  $("m5").textContent=d.mean5==null?"-":fv(d.mean5)+unit;
  $("voiced").textContent=d.voiced==null?"-":d.voiced+"초";
  $("share").textContent=d.ai_share==null?"-":Math.round(d.ai_share*100)+"%";
  $("ms").textContent=d.ms==null?"-":Math.round(d.ms)+" ms";
  $("th").textContent=d.thresh==null?"-":(mode==="score"?"50점 (LLR "+f2(d.thresh)+")":"LLR "+f2(d.thresh));
  $("file").textContent=d.file?("세션 "+d.session+" · "+(d.role==="caller"?"거는 쪽":"받는 쪽")+" 목소리"):"";
  draw(d);renderEvents(d);
}
let sel=null,sess=[];
const stampTxt=s=>s?(s.slice(4,6)+"/"+s.slice(6,8)+" "+s.slice(9,11)+":"+s.slice(11,13)+":"+s.slice(13,15)):"";
const curStamp=()=>{const x=sess.find(v=>v.id===sel);return x?x.stamp:"";};
const RES={ai_detected:["확정","det"],ai_suspected:["의심","sus"],human:["사람","hum"],analyzing:["분석 중","ana"]};
function renderSessions(){const box=$("slist");$("scount").textContent=sess.length?sess.length+"건":"";
  if(!sess.length){box.innerHTML='<div class="empty">기록이 없습니다</div>';return;}
  const cur=sel||(sess[0]&&sess[0].id);box.innerHTML="";
  for(const x of sess){const r=RES[x.result]||RES.analyzing;const row=document.createElement("div");row.className="srow"+(x.id===cur?" sel":"");
    row.innerHTML='<div class="t1">'+(x.live?'<span class="dot on"></span>':'')+stampTxt(x.stamp)+'<span class="tag '+r[1]+'">'+r[0]+'</span></div>'+
      '<div class="t2">'+mmss(x.dur)+' · 발화 '+x.voiced+'초 · '+(x.role==="caller"?"거는 쪽":"받는 쪽")+'</div>';
    row.addEventListener("click",()=>{sel=(x.id===sess[0].id&&x.live)?null:x.id;evKey="";zoom=null;stopAudio();renderSessions();tick();});
    box.appendChild(row);}
  const newLive=sel&&sess[0]&&sess[0].live&&sess[0].id!==sel;const b=$("liveBtn");
  b.style.display=sel?"inline-block":"none";b.textContent=newLive?"새 통화 진행 중 · 실시간 보기":"실시간 보기";b.className="btn"+(newLive?" hl":"");}
$("liveBtn").addEventListener("click",()=>{sel=null;evKey="";zoom=null;stopAudio();renderSessions();tick();});
async function loadSessions(){try{const r=await fetch("/sessions",{cache:"no-store"});sess=await r.json();renderSessions();}catch(e){}}
async function tick(){try{const r=await fetch("/data"+(sel?"?s="+encodeURIComponent(sel)+"&full=1":""),{cache:"no-store"});render(await r.json());}catch(e){$("liveTxt").textContent="대시보드 서버 연결 끊김";$("dot").className="dot";}}
loadSessions();tick();setInterval(tick,1000);setInterval(loadSessions,3000);window.addEventListener("resize",()=>last&&draw(last));
const cv=$("cv"),tip=$("tip");
cv.addEventListener("mousemove",e=>{const g=cv._geo;if(!g||!g.rows.length){return}const rect=cv.getBoundingClientRect();
  const t=g.tmin+(e.clientX-rect.left-g.L)/g.pw*(g.tmax-g.tmin);let best=null;
  for(const r of g.rows){if(r.llr==null||r.t<g.tmin||r.t>g.tmax)continue;if(!best||Math.abs(r.t-t)<Math.abs(best.t-t))best=r}
  if(!best){tip.style.display="none";return}
  tip.innerHTML=Math.floor(best.t/60)+"분 "+Math.round(best.t%60)+"초<br>1초 "+fv(best.llr)+" · 5초 "+fv(best.mean5)+" · 15초 "+fv(best.mean15)+(mode==="score"?'<br><span style="color:#8e8e93">LLR '+f2(best.llr)+'</span>':"");
  tip.style.display="block";tip.style.left=(e.clientX+14)+"px";tip.style.top=(e.clientY+14)+"px";});
cv.addEventListener("mouseleave",()=>tip.style.display="none");
// 비전공자용 설명 (i 아이콘에 마우스를 올리거나 누르면 표시)
const INFO={
 verdict:["상대방 목소리 판정","통화 상대의 목소리를 AI가 1초마다 듣고 판단합니다.<br>· <b style='display:inline;color:#34c759'>사람 목소리</b>: AI로 만든 흔적이 보이지 않음<br>· <b style='display:inline;color:#ff9f0a'>AI 음성 의심</b>: 최근 5초가 AI 쪽<br>· <b style='display:inline;color:#ff453a'>AI 음성 확정</b>: 최근 15초가 AI 쪽<br><span class='k'>1초 판단은 가끔 틀릴 수 있어서 여러 초를 평균 내어 결정합니다. 확정은 한 번 나면 통화가 끝날 때까지 유지됩니다.</span>"],
 risk:["위험도 (0~10)","최근 5초 동안의 목소리가 얼마나 AI 쪽에 가까운지를 0~10으로 나타냅니다.<br>· 0~5: 사람 쪽<br>· 6~10: 의심 수준<br><span class='k'>기록을 볼 때는 그 통화에서 가장 높았던 값을 보여줍니다. 잠깐 올라갔다 내려온 경우 최종 판정은 '사람'일 수 있습니다.</span>"],
 m15:["15초 AI 점수 (확정 기준)","최근 15초 동안 말한 부분을 평균 낸 점수입니다.<br><b style='display:inline'>50을 넘으면 AI 음성으로 확정</b>합니다.<br><span class='k'>0에 가까울수록 사람, 100에 가까울수록 AI 쪽입니다. 기록을 볼 때는 통화 마지막 15초 값입니다.</span>"],
 m5:["5초 AI 점수 (의심 기준)","최근 5초 동안 말한 부분을 평균 낸 점수입니다.<br><b style='display:inline'>50을 넘으면 '의심'</b>을 띄웁니다.<br><span class='k'>짧은 구간이라 빨리 반응하지만 흔들리기도 쉬워서, 확정은 15초 점수로 합니다.</span>"],
 voiced:["분석한 발화","실제로 말소리가 있었던 시간만 센 값입니다.<br><span class='k'>조용한 구간은 판단하지 않고 건너뜁니다.</span>"],
 share:["최근 1분 중 AI 쪽 비율","최근 60초 동안 1초 판단이 AI 쪽으로 나온 비율입니다.<br><span class='k'>진짜 사람 목소리도 가끔 1초 단위로는 AI 쪽으로 나올 수 있어서, 이 값만으로 판단하지 않고 5초·15초 평균을 씁니다.</span>"],
 ms:["1초 음성 처리 시간","1초 분량의 목소리를 AI가 판단하는 데 걸린 시간입니다.<br><span class='k'>1초(1000 ms)보다 짧으면 통화를 따라가며 실시간으로 판단할 수 있다는 뜻입니다.</span>"],
 th:["판정 기준","점수가 이 선을 넘으면 AI 쪽으로 봅니다.<br>0~100 점수에서는 <b style='display:inline'>50</b>, 원래 점수(LLR)로는 <b style='display:inline'>0</b>입니다.<br><span class='k'>같은 기준을 두 가지 방식으로 표현한 것입니다.</span>"],
 chart:["그래프 읽는 법","· <b style='display:inline'>점</b>: 1초마다의 판단 (빨간 점 = AI 쪽)<br>· <b style='display:inline;color:#8e8cff'>파란 선</b>: 5초 평균 (의심 기준)<br>· <b style='display:inline'>흰 선</b>: 15초 평균 (확정 기준)<br>· <b style='display:inline;color:#ff453a'>빨간 점선</b>: 판정 기준<br>· <b style='display:inline;color:#ff9f0a'>주황 띠</b> / <b style='display:inline;color:#ff453a'>빨간 띠</b>: 의심·확정의 근거가 된 구간<br><span class='k'>흰 선이 점선 위로 올라가면 AI 음성으로 확정됩니다. 그래프를 누르면 그 부분의 소리를 들을 수 있습니다.<br>그래프 위에서 <b style='display:inline'>마우스 휠</b>(트랙패드는 두 손가락 위아래 또는 벌리기)로 확대·축소하고, 확대한 뒤에는 <b style='display:inline'>끌어서</b> 좌우로 옮깁니다. '전체 보기'를 누르면 되돌아갑니다.</span>"],
 mode:["0~100 점수와 LLR","<b style='display:inline'>LLR</b>(로그 우도비)은 AI가 계산한 원래 점수로, 0보다 크면 AI 쪽, 작으면 사람 쪽입니다.<br><b style='display:inline'>0~100 점수</b>는 이것을 알아보기 쉽게 바꾼 값으로, 50이 기준입니다.<br><span class='k'>판정 결과는 두 방식이 똑같습니다. 확률(%)은 아닙니다.</span>"],
 sessions:["테스트 기록","지금까지 시험한 통화 목록입니다(최근 순).<br>태그는 그 통화의 최종 결과입니다: 확정 / 의심 / 사람.<br><span class='k'>확정 판정에는 15초 이상의 말소리가 필요해서, 15초 미만으로 말한 통화는 목록에서 뺐습니다. 누르면 그 통화를 다시 볼 수 있습니다.</span>"],
 events:["AI로 판단한 구간","AI가 '의심' 또는 '확정'을 띄우게 만든 실제 말소리 구간입니다.<br>· <b style='display:inline;color:#ff9f0a'>의심 근거 5초</b>: 의심이 뜨기 직전 5초<br>· <b style='display:inline;color:#ff453a'>확정 근거 15초</b>: 확정이 뜨기 직전 15초<br><span class='k'>눌러서 그 부분의 실제 소리를 들어볼 수 있습니다(보호 노이즈를 입히기 전 원래 소리). 마우스를 올리면 그래프에서 위치가 표시됩니다.</span>"],
 model:["탐지 모델","· <b style='display:inline'>XLS-R 300M</b>: 여러 나라 말소리를 미리 듣고 배운 음성 이해 모델 (말소리의 특징을 뽑음)<br>· <b style='display:inline'>AASIST</b>: 진짜 목소리와 AI로 만든 목소리를 가려내도록 만든 판별 모델<br><span class='k'>실제 iPhone 통화 녹음과 팀원 목소리 복제본으로 추가 학습했습니다.</span>"]
};
const itip=$("itip");let itipFor=null;
function showInfo(el){const v=INFO[el.dataset.k];if(!v)return;itipFor=el;
  itip.innerHTML="<b>"+v[0]+"</b>"+v[1];itip.style.display="block";
  const r=el.getBoundingClientRect(),w=itip.offsetWidth,h=itip.offsetHeight;
  let x=Math.min(Math.max(8,r.left+r.width/2-w/2),window.innerWidth-w-8),y=r.bottom+8;
  if(y+h>window.innerHeight-8)y=r.top-h-8;itip.style.left=x+"px";itip.style.top=y+"px";}
function hideInfo(){itip.style.display="none";itipFor=null;}
document.addEventListener("mouseover",e=>{const el=e.target.closest(".info");if(el)showInfo(el);else if(itipFor&&!e.target.closest(".itip"))hideInfo();});
document.addEventListener("focusin",e=>{const el=e.target.closest(".info");if(el)showInfo(el);});
document.addEventListener("click",e=>{const el=e.target.closest(".info");if(el){e.stopPropagation();itipFor===el?hideInfo():showInfo(el);}else if(!e.target.closest(".itip"))hideInfo();},true);
document.addEventListener("keydown",e=>{if(e.key==="Escape")hideInfo();});
window.addEventListener("scroll",hideInfo,true);
document.querySelectorAll("#seg button").forEach(b=>b.addEventListener("click",()=>{mode=b.dataset.m;try{localStorage.setItem("vgMode",mode)}catch(e){}evKey="";last&&render(last);}));
cv.addEventListener("click",e=>{if(dragged){dragged=false;return;}const g=cv._geo;if(!g||!g.rows.length)return;const rect=cv.getBoundingClientRect();
  const t=g.tmin+(e.clientX-rect.left-g.L)/g.pw*(g.tmax-g.tmin);
  const hit=evRows.filter(r=>t>=r.ev.start&&t<r.ev.end).sort((a,b)=>(a.ev.end-a.ev.start)-(b.ev.end-b.ev.start))[0];
  if(hit){hit.row.scrollIntoView({block:"nearest",behavior:"smooth"});
    hit.row.classList.remove("flash");void hit.row.offsetWidth;hit.row.classList.add("flash");
    hover={s:hit.ev.start,e:hit.ev.end,kind:hit.ev.kind};play(hit.ev.start,hit.ev.end,hit.row);
    setTimeout(()=>{hover=null;last&&draw(last);},1600);return;}
  play(Math.round(t)-2,Math.round(t)+3,null);});
// 확대·축소: 휠(트랙패드 위아래·핀치)로 마우스 위치를 중심으로, 가로 스크롤·끌기로 이동
function setZoom(a,b){const g=cv._geo;if(!g)return;const full=g.fmax-g.fmin;let w=b-a;
  if(w>=full-.5){zoom=null;}else{w=Math.max(10,w);a=Math.max(g.fmin,Math.min(a,g.fmax-w));zoom={a,b:a+w};}
  last&&render(last);}
cv.addEventListener("wheel",e=>{const g=cv._geo;if(!g||!g.rows.length)return;e.preventDefault();
  const rect=cv.getBoundingClientRect(),fx=Math.min(1,Math.max(0,(e.clientX-rect.left-g.L)/g.pw)),a=g.tmin,w=g.tmax-g.tmin;
  if(!e.ctrlKey&&Math.abs(e.deltaX)>Math.abs(e.deltaY)){if(!zoom)return;const dt=e.deltaX/g.pw*w;setZoom(a+dt,a+dt+w);return;}
  const k=Math.exp(Math.max(-.35,Math.min(.35,e.deltaY/(e.ctrlKey?100:500)))),nw=w*k,t=a+fx*w;setZoom(t-fx*nw,t-fx*nw+nw);},{passive:false});
cv.addEventListener("mousedown",e=>{if(!zoom||e.button!==0)return;drag={x:e.clientX,a:zoom.a,b:zoom.b};dragged=false;});
window.addEventListener("mousemove",e=>{if(!drag)return;const g=cv._geo,dx=e.clientX-drag.x;if(Math.abs(dx)>4)dragged=true;if(!dragged)return;
  cv.style.cursor="grabbing";tip.style.display="none";const dt=-dx/g.pw*(drag.b-drag.a);setZoom(drag.a+dt,drag.b+dt);});
window.addEventListener("mouseup",()=>{if(drag){drag=null;cv.style.cursor=zoom?"grab":"";}});
$("zoomReset").addEventListener("click",()=>{zoom=null;last&&render(last);});
</script></body></html>"""


def clip(dump: Path, name: str, start: float, end: float) -> bytes | None:
    """덤프 wav 의 [start, end) 초 구간을 wav 로. 덤프 폴더 안의 .wav 만 허용."""
    p = (dump / Path(name).name)
    if p.suffix != ".wav" or not p.exists():
        return None
    with wave.open(str(p), "rb") as w:
        sr, n = w.getframerate(), w.getnframes()
        a = max(0, int(start * sr))
        b = min(n, int(end * sr))
        if b <= a:
            return None
        w.setpos(a)
        frames = w.readframes(b - a)
        ch, sw = w.getnchannels(), w.getsampwidth()
    buf = BytesIO()
    with wave.open(buf, "wb") as o:
        o.setnchannels(ch)
        o.setsampwidth(sw)
        o.setframerate(sr)
        o.writeframes(frames)
    return buf.getvalue()


def make_handler(dump: Path, thresh: float):
    class H(BaseHTTPRequestHandler):
        def do_GET(self):
            url = urlparse(self.path)
            if url.path == "/audio":
                q = parse_qs(url.query)
                try:
                    body = clip(dump, q["f"][0], float(q["s"][0]), float(q["e"][0]))
                except (KeyError, ValueError, wave.Error, EOFError):
                    body = None
                if body is None:
                    self.send_error(404)
                    return
                ctype = "audio/wav"
            elif url.path == "/data":
                q = parse_qs(url.query)
                sid = q.get("s", [None])[0]
                data = snapshot(dump, thresh, sid, full=q.get("full", ["0"])[0] == "1")
                body = json.dumps(data, ensure_ascii=False).encode()
                ctype = "application/json; charset=utf-8"
            elif url.path == "/sessions":
                body = json.dumps(sessions(dump), ensure_ascii=False).encode()
                ctype = "application/json; charset=utf-8"
            elif url.path in ("/", "/index.html"):
                body, ctype = PAGE.encode(), "text/html; charset=utf-8"
            else:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *a):          # 1초마다 찍히는 접속 로그 끔
            pass
    return H


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump", default=os.environ.get("VOICEGUARD_DUMP_DIR") or str(DEFAULT_DUMP))
    ap.add_argument("--port", type=int, default=8090)
    ap.add_argument("--thresh", type=float,
                    default=float(os.environ.get("VOICEGUARD_THRESH", "0") or 0),
                    help="서버의 판정 기준 LLR (run_test_server.sh 두 번째 인자와 같게)")
    a = ap.parse_args()
    dump = Path(a.dump).resolve()
    print(f"대시보드  http://127.0.0.1:{a.port}   (덤프 {dump}, 기준 LLR {a.thresh:+g})")
    print("같은 네트워크의 다른 기기에서는 http://<이 Mac 주소>:%d   Ctrl+C 로 종료" % a.port)
    ThreadingHTTPServer(("0.0.0.0", a.port), make_handler(dump, a.thresh)).serve_forever()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
