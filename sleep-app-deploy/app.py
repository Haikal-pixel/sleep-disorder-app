"""Aplikasi Flask: Prediksi Gangguan Tidur.
Model dilatih saat aplikasi start (dataset kecil, hanya beberapa detik), jadi tidak perlu file model terpisah.
"""
import os
import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CSV_PATH = os.path.join(BASE_DIR, "Sleep_health_and_lifestyle_dataset.csv")

# ---------- Data & preprocessing ----------
df = pd.read_csv(CSV_PATH)
data = df.copy()
data["Sleep Disorder"] = data["Sleep Disorder"].fillna("None")
data = data.drop(columns=["Person ID"])
bp = data["Blood Pressure"].str.split("/", expand=True).astype(int)
data["systolic_bp"], data["diastolic_bp"] = bp[0], bp[1]
data = data.drop(columns=["Blood Pressure"])
data["BMI Category"] = data["BMI Category"].replace("Normal Weight", "Normal")

CAT_COLS = ["Gender", "Occupation", "BMI Category"]
FEATURES = ["Gender", "Age", "Occupation", "Sleep Duration", "Quality of Sleep",
            "Physical Activity Level", "Stress Level", "BMI Category", "Heart Rate",
            "Daily Steps", "systolic_bp", "diastolic_bp"]

encoders = {}
enc = data.copy()
for col in CAT_COLS:
    encoders[col] = LabelEncoder().fit(enc[col])
    enc[col] = encoders[col].transform(enc[col])
target_encoder = LabelEncoder().fit(enc["Sleep Disorder"])
enc["Sleep Disorder"] = target_encoder.transform(enc["Sleep Disorder"])

X, y = enc[FEATURES], enc["Sleep Disorder"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)

# ---------- Latih & pilih model terbaik ----------
models = {
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=200, random_state=42),
}
scores = {}
for name, m in models.items():
    m.fit(X_train, y_train)
    scores[name] = accuracy_score(y_test, m.predict(X_test))
best_name = max(scores, key=scores.get)
model, accuracy = models[best_name], scores[best_name]
print(f"Model: {best_name} | akurasi uji: {accuracy:.1%}")

from flask import Flask, request, jsonify, Response

# ---------- Metadata untuk antarmuka ----------
LABEL_ID = {"None": "Tidak Ada Gangguan Tidur", "Insomnia": "Insomnia", "Sleep Apnea": "Sleep Apnea"}

def _samples():
    out = {}
    for cls, title in [("None", "Sehat"), ("Insomnia", "Pola Insomnia"), ("Sleep Apnea", "Pola Sleep Apnea")]:
        row = data[data["Sleep Disorder"] == cls].iloc[0]
        out[title] = {f: (row[f].item() if hasattr(row[f], "item") else row[f]) for f in FEATURES}
    return out

META = {
    "accuracy": round(float(accuracy) * 100, 1),
    "model": best_name,
    "n_data": int(len(data)),
    "occupations": sorted(data["Occupation"].unique().tolist()),
    "importance": sorted(
        [{"feature": f, "value": round(float(v) * 100, 1)} for f, v in zip(FEATURES, model.feature_importances_)],
        key=lambda d: -d["value"])[:6],
    "samples": _samples(),
}

FEATURE_LABEL = {
    "Gender": "Jenis kelamin", "Age": "Usia", "Occupation": "Pekerjaan", "Sleep Duration": "Durasi tidur",
    "Quality of Sleep": "Kualitas tidur", "Physical Activity Level": "Aktivitas fisik", "Stress Level": "Tingkat stres",
    "BMI Category": "Kategori BMI", "Heart Rate": "Detak jantung", "Daily Steps": "Langkah harian",
    "systolic_bp": "Tekanan sistolik", "diastolic_bp": "Tekanan diastolik",
}
META["importance"] = [{"feature": FEATURE_LABEL[d["feature"]], "value": d["value"]} for d in META["importance"]]

ADVICE = {
    "None": ["Pertahankan jadwal tidur yang konsisten setiap hari.",
             "Jaga aktivitas fisik rutin dan pola makan seimbang.",
             "Batasi layar gawai 1 jam sebelum tidur."],
    "Insomnia": ["Tetapkan jam tidur & bangun yang konsisten, termasuk akhir pekan.",
                 "Kurangi kafein setelah siang dan hindari layar sebelum tidur.",
                 "Coba teknik relaksasi (pernapasan, meditasi) untuk menurunkan stres.",
                 "Jika berlangsung >3 minggu, konsultasikan dengan dokter/psikolog."],
    "Sleep Apnea": ["Periksakan diri ke dokter untuk evaluasi (mis. studi tidur/polisomnografi).",
                    "Menjaga berat badan ideal dapat membantu mengurangi gejala.",
                    "Hindari alkohol/obat penenang menjelang tidur; coba tidur menyamping.",
                    "Perhatikan gejala: mendengkur keras, tersedak saat tidur, kantuk berlebih di siang hari."],
}

def _insights(v):
    tips = []
    if v["Sleep Duration"] < 6:  tips.append(("warn", "Durasi tidur di bawah 6 jam (rekomendasi dewasa 7–9 jam)."))
    elif v["Sleep Duration"] >= 7: tips.append(("ok", "Durasi tidur sudah memadai (≥ 7 jam)."))
    if v["Quality of Sleep"] <= 5: tips.append(("warn", "Kualitas tidur tergolong rendah."))
    if v["Stress Level"] >= 7:     tips.append(("warn", "Tingkat stres tinggi dapat mengganggu tidur."))
    if v["BMI Category"] in ("Overweight", "Obese"): tips.append(("warn", f"Kategori BMI {v['BMI Category']} berkaitan dengan risiko gangguan tidur."))
    if v["systolic_bp"] >= 130 or v["diastolic_bp"] >= 85: tips.append(("warn", "Tekanan darah cenderung tinggi."))
    if v["Physical Activity Level"] >= 60: tips.append(("ok", "Aktivitas fisik Anda baik."))
    if v["Daily Steps"] < 5000:    tips.append(("warn", "Langkah harian rendah (<5.000)."))
    return [{"type": t, "text": s} for t, s in tips][:5]

NUM_RANGES = {"Age": (10, 100), "Sleep Duration": (2, 12), "Quality of Sleep": (1, 10), "Physical Activity Level": (0, 180),
              "Stress Level": (1, 10), "Heart Rate": (35, 200), "Daily Steps": (0, 60000),
              "systolic_bp": (70, 250), "diastolic_bp": (40, 150)}

def parse_input(payload):
    v = {}
    for col in CAT_COLS:
        val = payload.get(col)
        if val not in encoders[col].classes_:
            raise ValueError(f"Nilai '{val}' tidak valid untuk {FEATURE_LABEL[col]}.")
        v[col] = val
    for col, (lo, hi) in NUM_RANGES.items():
        try:
            x = float(payload.get(col))
        except (TypeError, ValueError):
            raise ValueError(f"{FEATURE_LABEL[col]} harus berupa angka.")
        if not lo <= x <= hi:
            raise ValueError(f"{FEATURE_LABEL[col]} harus antara {lo} dan {hi}.")
        v[col] = x
    return v

# ---------- Halaman web ----------
INDEX_HTML = r"""<!doctype html>
<html lang="id">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Prediksi Gangguan Tidur</title>
<style>
:root{
  --bg1:#0f172a; --bg2:#1e1b4b; --card:rgba(255,255,255,.07); --line:rgba(255,255,255,.12);
  --txt:#e8eaf6; --mute:#9aa3c7; --acc:#8b7bff; --acc2:#4fd1c5;
  --ok:#34d399; --warn:#fbbf24; --bad:#fb7185;
}
*{box-sizing:border-box}
body{margin:0;font-family:Inter,system-ui,-apple-system,"Segoe UI",Roboto,sans-serif;color:var(--txt);
  background:radial-gradient(1200px 600px at 10% -10%,#312e81 0,transparent 60%),
             radial-gradient(900px 500px at 100% 0,#115e59 0,transparent 55%),
             linear-gradient(160deg,var(--bg1),var(--bg2));min-height:100vh}
.wrap{max-width:1150px;margin:0 auto;padding:28px 18px 50px}
header{display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:14px;margin-bottom:22px}
h1{margin:0;font-size:1.7rem;letter-spacing:-.02em}
h1 span{background:linear-gradient(90deg,var(--acc),var(--acc2));-webkit-background-clip:text;background-clip:text;color:transparent}
.sub{color:var(--mute);margin:4px 0 0;font-size:.92rem}
.badges{display:flex;gap:8px;flex-wrap:wrap}
.badge{padding:6px 12px;border-radius:999px;background:var(--card);border:1px solid var(--line);font-size:.8rem;color:var(--mute)}
.badge b{color:var(--txt)}
.grid{display:grid;grid-template-columns:1.15fr .85fr;gap:18px}
@media(max-width:900px){.grid{grid-template-columns:1fr}}
.card{background:var(--card);border:1px solid var(--line);border-radius:20px;padding:22px;backdrop-filter:blur(10px)}
.card h2{margin:0 0 14px;font-size:1.05rem}
.sec{font-size:.72rem;letter-spacing:.12em;text-transform:uppercase;color:var(--acc2);margin:18px 0 10px;font-weight:700}
.sec:first-of-type{margin-top:0}
.row{display:grid;grid-template-columns:1fr 1fr;gap:12px}
@media(max-width:560px){.row{grid-template-columns:1fr}}
label{display:block;font-size:.82rem;color:var(--mute);margin-bottom:5px}
label .val{float:right;color:var(--txt);font-weight:700}
input[type=number],select{width:100%;padding:10px 12px;border-radius:12px;border:1px solid var(--line);background:rgba(15,23,42,.6);color:var(--txt);font-size:.95rem;outline:none}
input[type=number]:focus,select:focus{border-color:var(--acc);box-shadow:0 0 0 3px rgba(139,123,255,.25)}
select option{background:#1e1b4b}
.field{margin-bottom:12px}
input[type=range]{width:100%;accent-color:var(--acc)}
.chips{display:flex;gap:8px;flex-wrap:wrap;margin-bottom:16px}
.chip{cursor:pointer;border:1px dashed var(--line);background:transparent;color:var(--txt);padding:7px 12px;border-radius:999px;font-size:.8rem;transition:.2s}
.chip:hover{border-color:var(--acc);background:rgba(139,123,255,.15)}
button.go{width:100%;margin-top:8px;padding:14px;border:0;border-radius:14px;font-size:1rem;font-weight:700;color:#fff;cursor:pointer;
  background:linear-gradient(90deg,var(--acc),#6366f1 55%,var(--acc2));box-shadow:0 10px 30px rgba(99,102,241,.35);transition:.2s}
button.go:hover{transform:translateY(-1px);filter:brightness(1.08)}
button.go:disabled{opacity:.6;cursor:wait}
.side{position:sticky;top:16px;align-self:start}
.placeholder{text-align:center;color:var(--mute);padding:34px 10px}
.placeholder .big{font-size:3rem}
.result{display:none;animation:rise .5s ease}
@keyframes rise{from{opacity:0;transform:translateY(12px)}to{opacity:1;transform:none}}
.verdict{border-radius:16px;padding:18px;text-align:center;border:1px solid var(--line)}
.verdict .emoji{font-size:2.6rem}
.verdict .name{font-size:1.45rem;font-weight:800;margin:4px 0 2px}
.verdict .conf{color:var(--mute);font-size:.9rem}
.v-None{background:linear-gradient(160deg,rgba(52,211,153,.22),rgba(52,211,153,.05))}
.v-Insomnia{background:linear-gradient(160deg,rgba(251,191,36,.22),rgba(251,191,36,.05))}
.v-SleepApnea{background:linear-gradient(160deg,rgba(251,113,133,.24),rgba(251,113,133,.05))}
.bars{margin:16px 0}
.bar{margin-bottom:10px}
.bar .top{display:flex;justify-content:space-between;font-size:.84rem;margin-bottom:4px}
.track{height:10px;background:rgba(255,255,255,.09);border-radius:99px;overflow:hidden}
.fill{height:100%;width:0;border-radius:99px;transition:width .9s cubic-bezier(.2,.8,.2,1)}
h3{font-size:.9rem;margin:16px 0 8px}
ul{margin:0;padding:0;list-style:none}
li{font-size:.86rem;padding:8px 10px;border-radius:10px;background:rgba(255,255,255,.05);margin-bottom:6px;line-height:1.35}
li.ok{border-left:3px solid var(--ok)} li.warn{border-left:3px solid var(--warn)} li.tip{border-left:3px solid var(--acc)}
.err{display:none;background:rgba(251,113,133,.15);border:1px solid var(--bad);color:#ffd5dc;padding:10px 12px;border-radius:12px;margin-top:10px;font-size:.88rem}
.imp .bar .fill{background:linear-gradient(90deg,var(--acc),var(--acc2))}
.foot{margin-top:18px;font-size:.76rem;color:var(--mute);text-align:center;line-height:1.5}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div>
      <h1>😴 Prediksi <span>Gangguan Tidur</span></h1>
      <p class="sub">Isi data gaya hidup & kesehatan Anda, lalu lihat hasil prediksi model machine learning.</p>
    </div>
    <div class="badges" id="badges"></div>
  </header>

  <div class="grid">
    <div class="card">
      <h2>📝 Data Anda</h2>
      <div class="chips" id="chips"><span style="color:var(--mute);font-size:.8rem;align-self:center">Coba contoh:</span></div>
      <form id="f" onsubmit="return false">
        <div class="sec">Profil</div>
        <div class="row">
          <div class="field"><label>Jenis kelamin</label>
            <select id="Gender"><option value="Male">Laki-laki</option><option value="Female">Perempuan</option></select></div>
          <div class="field"><label>Usia (tahun)</label><input type="number" id="Age" value="35" min="10" max="100"></div>
        </div>
        <div class="field"><label>Pekerjaan</label><select id="Occupation"></select></div>

        <div class="sec">Pola tidur</div>
        <div class="field"><label>Durasi tidur (jam) <span class="val" id="v_Sleep Duration"></span></label>
          <input type="range" id="Sleep Duration" min="4" max="10" step="0.1" value="7"></div>
        <div class="field"><label>Kualitas tidur (1–10) <span class="val" id="v_Quality of Sleep"></span></label>
          <input type="range" id="Quality of Sleep" min="1" max="10" step="1" value="7"></div>
        <div class="field"><label>Tingkat stres (1–10) <span class="val" id="v_Stress Level"></span></label>
          <input type="range" id="Stress Level" min="1" max="10" step="1" value="5"></div>

        <div class="sec">Aktivitas & kesehatan</div>
        <div class="field"><label>Aktivitas fisik (menit/hari) <span class="val" id="v_Physical Activity Level"></span></label>
          <input type="range" id="Physical Activity Level" min="0" max="120" step="5" value="45"></div>
        <div class="row">
          <div class="field"><label>Langkah harian</label><input type="number" id="Daily Steps" value="7000" min="0" step="100"></div>
          <div class="field"><label>Detak jantung (bpm)</label><input type="number" id="Heart Rate" value="70" min="35" max="200"></div>
        </div>
        <div class="row">
          <div class="field"><label>Tekanan sistolik</label><input type="number" id="systolic_bp" value="120" min="70" max="250"></div>
          <div class="field"><label>Tekanan diastolik</label><input type="number" id="diastolic_bp" value="80" min="40" max="150"></div>
        </div>
        <div class="field"><label>Kategori BMI</label>
          <select id="BMI Category"><option value="Normal">Normal</option><option value="Overweight">Kelebihan berat badan (Overweight)</option><option value="Obese">Obesitas (Obese)</option></select></div>

        <button class="go" id="btn">🔮 Prediksi Sekarang</button>
        <div class="err" id="err"></div>
      </form>
    </div>

    <div class="side">
      <div class="card">
        <h2>📊 Hasil Prediksi</h2>
        <div class="placeholder" id="ph"><div class="big">🌙</div><p>Hasil prediksi akan muncul di sini setelah Anda menekan tombol <b>Prediksi Sekarang</b>.</p></div>
        <div class="result" id="res">
          <div class="verdict" id="verdict"><div class="emoji" id="emoji"></div><div class="name" id="name"></div><div class="conf" id="conf"></div></div>
          <div class="bars" id="bars"></div>
          <h3>🔎 Catatan dari data Anda</h3><ul id="insights"></ul>
          <h3>💡 Saran</h3><ul id="advice"></ul>
        </div>
      </div>
      <div class="card imp" style="margin-top:18px">
        <h2>🧠 Faktor paling berpengaruh pada model</h2>
        <div id="imp"></div>
      </div>
    </div>
  </div>
  <div class="foot">⚠️ Hanya untuk tujuan edukasi — bukan pengganti diagnosis dokter. Model dilatih dari dataset kecil (374 baris) sehingga hasilnya bersifat indikatif.</div>
</div>

<script>
const NUM = ["Age","Sleep Duration","Quality of Sleep","Physical Activity Level","Stress Level","Heart Rate","Daily Steps","systolic_bp","diastolic_bp"];
const CAT = ["Gender","Occupation","BMI Category"];
const COLORS = {"None":"#34d399","Insomnia":"#fbbf24","Sleep Apnea":"#fb7185"};
const EMOJI = {"None":"😊","Insomnia":"🥱","Sleep Apnea":"😮‍💨"};
const $ = id => document.getElementById(id);

function bindSliders(){
  document.querySelectorAll('input[type=range]').forEach(r=>{
    const out=$('v_'+r.id); const upd=()=>out.textContent=r.value; r.addEventListener('input',upd); upd();
  });
}
function setValues(obj){
  [...NUM,...CAT].forEach(k=>{ if(obj[k]!==undefined && $(k)){ $(k).value=obj[k]; } });
  document.querySelectorAll('input[type=range]').forEach(r=>$('v_'+r.id).textContent=r.value);
}
function bar(label,pct,color){
  return `<div class="bar"><div class="top"><span>${label}</span><b>${pct.toFixed(1)}%</b></div>
  <div class="track"><div class="fill" style="background:${color}" data-w="${pct}"></div></div></div>`;
}
function animate(root){ requestAnimationFrame(()=>requestAnimationFrame(()=>root.querySelectorAll('.fill').forEach(f=>f.style.width=f.dataset.w+'%'))); }

async function init(){
  const m = await (await fetch('meta')).json();
  $('badges').innerHTML = `<span class="badge">Model: <b>${m.model}</b></span><span class="badge">Akurasi uji: <b>${m.accuracy}%</b></span><span class="badge">Data: <b>${m.n_data}</b> baris</span>`;
  $('Occupation').innerHTML = m.occupations.map(o=>`<option>${o}</option>`).join('');
  $('Occupation').value = 'Engineer';
  Object.entries(m.samples).forEach(([t,v])=>{
    const c=document.createElement('button'); c.type='button'; c.className='chip'; c.textContent=t;
    c.onclick=()=>{ setValues(v); }; $('chips').appendChild(c);
  });
  const mx = Math.max(...m.importance.map(i=>i.value));
  $('imp').innerHTML = m.importance.map(i=>bar(i.feature,i.value,'')).join('');
  animate($('imp'));
  bindSliders();
}

$('btn').onclick = async ()=>{
  const payload={}; [...NUM,...CAT].forEach(k=>payload[k]=$(k).value);
  const btn=$('btn'), err=$('err'); err.style.display='none'; btn.disabled=true; btn.textContent='⏳ Menganalisis...';
  try{
    const r=await fetch('predict',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(payload)});
    const d=await r.json(); if(!r.ok) throw new Error(d.error||'Terjadi kesalahan');
    $('ph').style.display='none'; $('res').style.display='block';
    const v=$('verdict'); v.className="verdict v-"+d.label.replace(" ",""); $('emoji').textContent=EMOJI[d.label]; $('name').textContent=d.label_id;
    $('conf').textContent='Tingkat keyakinan model: '+d.confidence.toFixed(1)+'%';
    $('bars').innerHTML=d.probabilities.map(p=>bar(p.label_id,p.prob,COLORS[p.label])).join(''); animate($('bars'));
    $('insights').innerHTML=d.insights.length? d.insights.map(i=>`<li class="${i.type}">${i.text}</li>`).join('') : '<li class="tip">Tidak ada catatan khusus.</li>';
    $('advice').innerHTML=d.advice.map(a=>`<li class="tip">${a}</li>`).join('');
    $('res').scrollIntoView({behavior:'smooth',block:'nearest'});
  }catch(e){ err.textContent='⚠️ '+e.message; err.style.display='block'; }
  btn.disabled=false; btn.textContent='🔮 Prediksi Sekarang';
};
init();
</script>
</body>
</html>"""

# ---------- Flask ----------
app = Flask(__name__)

@app.get("/")
def index():
    return Response(INDEX_HTML, mimetype="text/html")

@app.get("/meta")
def meta():
    return jsonify(META)

@app.post("/predict")
def predict():
    try:
        v = parse_input(request.get_json(force=True, silent=True) or {})
    except ValueError as e:
        return jsonify({"error": str(e)}), 400
    row = {c: (encoders[c].transform([v[c]])[0] if c in CAT_COLS else v[c]) for c in FEATURES}
    X_new = pd.DataFrame([row], columns=FEATURES)
    proba = model.predict_proba(X_new)[0]
    classes = target_encoder.inverse_transform(model.classes_)
    k = int(np.argmax(proba)); label = str(classes[k])
    return jsonify({
        "label": label, "label_id": LABEL_ID[label], "confidence": float(proba[k] * 100),
        "probabilities": sorted(
            [{"label": str(c), "label_id": LABEL_ID[str(c)], "prob": float(p * 100)} for c, p in zip(classes, proba)],
            key=lambda d: -d["prob"]),
        "insights": _insights(v), "advice": ADVICE[label],
    })

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)))
