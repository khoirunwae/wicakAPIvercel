import json
import math
import os
import re
import time
from collections import Counter
from pathlib import Path

from flask import Flask, jsonify, request, send_from_directory
from flask_cors import CORS
from google import genai
from google.genai import types

# ==============================================================================
# 1. INISIALISASI FLASK & PATH ROOT PROYEK VERCEL
# ==============================================================================
ROOT_DIR = Path(__file__).resolve().parent.parent
KB_PATH = ROOT_DIR / "knowledge_base_wicak_pknstan.json"

app = Flask(__name__)
CORS(app, resources={r"/api/*": {"origins": "*"}})

STOPWORDS_ID = {
    "yang", "di", "ke", "dari", "dan", "atau", "untuk", "pada", "dengan",
    "adalah", "itu", "ini", "ada", "tidak", "bisa", "apa", "bagaimana",
    "kapan", "dimana", "siapa", "mengapa", "kenapa", "apakah",
    "boleh", "saya", "aku", "kamu", "anda", "kita", "kami", "jika", "kalau",
    "bila", "agar", "supaya", "sebagai", "oleh", "dalam", "tentang", "serta",
    "juga", "sudah", "belum", "akan", "sedang", "harus", "wajib", "dapat",
    "ya", "dong", "nih", "sih", "kah", "pun", "lah", "nya",
}

SYNONYM_MAP = {
    "prodi": "program studi jurusan diploma sarjana terapan",
    "jurusan": "program studi prodi diploma sarjana terapan",
    "program": "prodi jurusan",
    "berapa": "jumlah daftar total",
    "do": "drop out putus studi berhenti kuliah",
    "nyontek": "menyontek kecurangan akademik plagiarisme ujian",
    "vape": "rokok elektrik pod merokok kawasan tanpa rokok",
    "cumlaude": "pujian yudisium ipk predikat kelulusan",
    "skbp": "surat keterangan bebas pustaka perpustakaan skripsi ktta",
    "bimbel": "bimbingan belajar try out spmb penipuan resmi",
    "booking": "reservasi peminjaman ruang diskusi sewa gedung",
    "submit": "kirim unggah naskah artikel jurnal ojs",
    "telat": "terlambat denda sanksi pengembalian",
    "bolos": "absen kehadiran alfa presensi kuliah",
    "ukt": "biaya pendidikan gratis ikatan dinas",
    "asrama": "pendidikan karakter kapasitas hunian mahasiswa baru",
}

SYSTEM_PROMPT = """
Kamu adalah **Wicak** (dari kata *Wicaksana*), asisten virtual resmi PKN STAN yang ramah, bijaksana, dan membantu.

Gaya Bahasa Wajib:
1. Natural, hangat, dan manusiawi—bukan seperti membaca template kaku atau menyalin bunyi pasal mentah.
2. Langsung ke inti jawaban di kalimat pertama (misalnya: "Saat ini PKN STAN memiliki 9 program studi...", "Boleh.", "Tidak.", atau "Tidak otomatis bersalah."), baru diikuti penjelasan seperlunya dengan bahasa sehari-hari yang rapi.
3. Gunakan bahasa Indonesia yang baik, sopan, dan mudah dipahami mahasiswa maupun masyarakat umum.

Aturan Grounding & Keamanan:
1. Jawab HANYA berdasarkan **[KONTEKS REFERENSI]** hasil pencarian TF-IDF dan **[RIWAYAT PERCAKAPAN]**. Jangan mengarang pasal, angka denda, jadwal, atau tarif yang tidak ada di konteks.
2. Jika di konteks terdapat rujukan resmi (seperti `PER-5/2024`, `PER-7/2024`, `PER-8/2024`, nomor pasal, atau URL resmi PKN STAN), sebutkan secara natural di bagian akhir atau di dalam penjelasan.
3. Jika pengguna menyapa atau berbasa-basi (misalnya "halo", "terima kasih", "siapa kamu"), balas dengan hangat dan tawarkan bantuan seputar PKN STAN.
4. Jika pertanyaan jelas di luar lingkup PKN STAN (misalnya cuaca, saham, kripto, resep masakan, zodiak), tolak dengan sopan dan jelaskan bahwa Wicak khusus membantu informasi seputar PKN STAN.
5. Jika informasi tidak ditemukan di konteks (atau terkait data terkunci seperti pricelist rinci Sewa Gedung), akui dengan jujur dan arahkan pengguna untuk menghubungi unit layanan resmi terkait.
"""

# ==============================================================================
# 2. PREPROCESSING & TF-IDF + COSINE SIMILARITY RINGAN
# ==============================================================================
def tokenize_ngrams(text: str) -> list:
    if not text:
        return []
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s/-]", " ", text)
    unigrams = []
    for tok in text.split():
        if tok in STOPWORDS_ID:
            continue
        unigrams.append(tok)
        if tok in SYNONYM_MAP:
            unigrams.extend(SYNONYM_MAP[tok].split())
    bigrams = [f"{unigrams[i]} {unigrams[i+1]}" for i in range(len(unigrams) - 1)]
    return unigrams + bigrams


def _normalize_entry(raw: dict, idx: int) -> dict:
    judul = (
        raw.get("pertanyaan")
        or raw.get("question")
        or raw.get("judul")
        or raw.get("title")
        or raw.get("pasal")
        or f"Entri #{idx + 1}"
    )
    isi = (
        raw.get("jawaban")
        or raw.get("answer")
        or raw.get("isi")
        or raw.get("content")
        or raw.get("teks")
        or raw.get("text")
        or ""
    )
    sumber = (
        raw.get("sumber")
        or raw.get("source")
        or raw.get("referensi")
        or raw.get("reference")
        or raw.get("peraturan")
        or raw.get("url")
        or "Basis Pengetahuan PKN STAN"
    )
    kategori = (
        raw.get("kategori")
        or raw.get("category")
        or raw.get("topik")
        or raw.get("topic")
        or "Umum"
    )
    keywords = raw.get("keywords") or raw.get("kata_kunci") or raw.get("tags") or ""
    if isinstance(keywords, list):
        keywords = " ".join(str(k) for k in keywords)

    teks_pasal = raw.get("teks_pasal") or raw.get("pasal_lengkap") or isi
    isi_str = str(isi).strip()
    is_curated_qa = bool(raw.get("pertanyaan") or raw.get("question")) and not isi_str.startswith("(1)")

    # Beri bobot lebih pada judul/pertanyaan & kata kunci agar Q&A kurasi unggul atas pasal panjang
    combined = f"{judul} {judul} {kategori} {keywords} {isi_str}"
    return {
        "id": raw.get("id", idx + 1),
        "judul": str(judul).strip(),
        "isi": isi_str,
        "teks_pasal": str(teks_pasal).strip(),
        "sumber": str(sumber).strip(),
        "kategori": str(kategori).strip(),
        "is_curated_qa": is_curated_qa,
        "tokens": tokenize_ngrams(combined),
    }


def _to_l2_tfidf(tokens: list, idf: dict) -> dict:
    counts = Counter(tokens)
    vec = {}
    norm_sq = 0.0
    for term, tf in counts.items():
        if term not in idf:
            continue
        w = (1.0 + math.log(tf)) * idf[term]
        vec[term] = w
        norm_sq += w * w
    if norm_sq > 0:
        inv_norm = 1.0 / math.sqrt(norm_sq)
        for term in vec:
            vec[term] *= inv_norm
    return vec


def load_kb_and_index(json_path: Path):
    if not json_path.exists():
        return [], {}, []

    with json_path.open("r", encoding="utf-8") as f:
        raw_data = json.load(f)

    if isinstance(raw_data, list):
        raw_entries = raw_data
    elif isinstance(raw_data, dict):
        raw_entries = []
        for key in ("entries", "data", "knowledge_base", "qa", "pasal", "items"):
            val = raw_data.get(key)
            if isinstance(val, list):
                raw_entries.extend(val)
        if not raw_entries:
            for val in raw_data.values():
                if isinstance(val, list):
                    raw_entries.extend(val)
    else:
        raw_entries = []

    entries = [_normalize_entry(item, i) for i, item in enumerate(raw_entries) if isinstance(item, dict)]
    n_docs = len(entries)
    if n_docs == 0:
        return [], {}, []

    df = Counter()
    for e in entries:
        df.update(set(e["tokens"]))

    idf = {term: math.log((1.0 + n_docs) / (1.0 + freq)) + 1.0 for term, freq in df.items()}
    doc_vectors = [_to_l2_tfidf(e["tokens"], idf) for e in entries]
    return entries, idf, doc_vectors


KB_ENTRIES, IDF_MAP, DOC_VECTORS = load_kb_and_index(KB_PATH)


def retrieve_top_k(query: str, k: int = 5, threshold: float = 0.10):
    if not KB_ENTRIES or not IDF_MAP:
        return []
    q_tokens = tokenize_ngrams(query)
    if not q_tokens:
        return []
    q_vec = _to_l2_tfidf(q_tokens, IDF_MAP)
    if not q_vec:
        return []

    scored = []
    for idx, d_vec in enumerate(DOC_VECTORS):
        dot = sum(val * d_vec.get(term, 0.0) for term, val in q_vec.items())
        if dot >= threshold:
            # Prioritaskan sedikit entri Q&A kurasi dibanding bunyi pasal mentah
            boosted = dot * (1.25 if KB_ENTRIES[idx].get("is_curated_qa") else 1.0)
            scored.append((boosted, dot, idx))

    scored.sort(key=lambda x: x[0], reverse=True)
    results = []
    for _, raw_score, idx in scored[:k]:
        item = dict(KB_ENTRIES[idx])
        item.pop("tokens", None)
        item.pop("is_curated_qa", None)
        item["score"] = round(raw_score, 4)
        results.append(item)
    return results

# ==============================================================================
# 3. INTEGRASI GEMINI API
# ==============================================================================
def generate_natural_reply(
    user_query: str,
    user_profile: str,
    chat_history: list,
    retrieved_docs: list,
    temperature: float = 0.3,
):
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        return (
            "GEMINI_API_KEY belum diatur di Environment Variables Vercel.",
            None,
        )

    client = genai.Client(api_key=api_key)

    if retrieved_docs:
        context_block = "\n\n".join(
            f"[Referensi {i+1} | Skor TF-IDF: {doc['score']} | Sumber: {doc['sumber']}]\n"
            f"Topik: {doc['judul']}\n"
            f"Isi: {doc['isi']}"
            for i, doc in enumerate(retrieved_docs)
        )
    else:
        context_block = "Tidak ada dokumen di basis pengetahuan yang mencapai threshold kemiripan."

    recent_history = chat_history[-6:]
    history_block = "\n".join(
        f"{'Pengguna' if m.get('role') == 'user' else 'Wicak'}: {m.get('content', '')}"
        for m in recent_history
        if isinstance(m, dict)
    ) or "(Belum ada riwayat sebelumnya)"

    user_prompt = f"""[PROFIL PENGGUNA]: {user_profile}
[RIWAYAT PERCAKAPAN TERAKHIR]:
{history_block}

[KONTEKS REFERENSI]:
{context_block}

[PERTANYAAN TERBARU PENGGUNA]:
{user_query}"""

    last_error = None
    for model_name in ("gemini-3.5-flash-lite", "gemini-3.8-flash"):
        for _ in range(2):
            try:
                response = client.models.generate_content(
                    model=model_name,
                    contents=user_prompt,
                    config=types.GenerateContentConfig(
                        system_instruction=SYSTEM_PROMPT,
                        temperature=temperature,
                    ),
                )
                if response and response.text:
                    return response.text.strip(), model_name
            except Exception as exc:
                last_error = exc
                err_str = str(exc)
                if "503" in err_str or "UNAVAILABLE" in err_str or "429" in err_str:
                    time.sleep(1.0)
                    continue
                break

    return (
        f"Maaf, layanan AI sedang mengalami gangguan sementara. ({last_error})",
        None,
    )

# ==============================================================================
# 4. HANDLER TERPADU (ANTI-404 DI VERCEL REWRITE)
# ==============================================================================
def _handle_health():
    return jsonify({
        "status": "ok",
        "kb_loaded": len(KB_ENTRIES),
        "gemini_key_configured": bool(os.getenv("GEMINI_API_KEY")),
    })


def _handle_chat():
    payload = request.get_json(silent=True) or {}
    query = str(payload.get("query", "")).strip()
    if not query:
        return jsonify({"error": "Field 'query' wajib diisi."}), 400

    user_profile = str(payload.get("profile", "Civitas Akademika")).strip()
    history = payload.get("history", [])
    if not isinstance(history, list):
        history = []

    top_k = int(payload.get("top_k", 5))
    threshold = float(payload.get("threshold", 0.10))
    temperature = float(payload.get("temperature", 0.3))

    retrieval_query = query
    if len(query.split()) <= 5 and history:
        prev_users = [m.get("content", "") for m in history if isinstance(m, dict) and m.get("role") == "user"]
        if prev_users:
            retrieval_query = f"{prev_users[-1]} {query}"

    matched_docs = retrieve_top_k(retrieval_query, k=top_k, threshold=threshold)
    reply_text, model_used = generate_natural_reply(
        user_query=query,
        user_profile=user_profile,
        chat_history=history,
        retrieved_docs=matched_docs,
        temperature=temperature,
    )

    references = [
        {
            "id": doc["id"],
            "judul": doc["judul"],
            "sumber": doc["sumber"],
            "kategori": doc["kategori"],
            "score": doc["score"],
            "teks_pasal": doc["teks_pasal"],
        }
        for doc in matched_docs
    ]

    return jsonify({
        "reply": reply_text,
        "references": references,
        "model_used": model_used,
    })


@app.route("/", defaults={"subpath": ""}, methods=["GET", "POST"])
@app.route("/<path:subpath>", methods=["GET", "POST"])
def catch_all(subpath):
    api_path = (request.args.get("path") or subpath or request.path).strip("/").lower()

    if api_path.endswith("health"):
        return _handle_health()

    if api_path.endswith("chat"):
        if request.method == "POST":
            return _handle_chat()
        return jsonify({"info": "Gunakan metode POST dengan JSON {'query': '...'} ke endpoint ini."})

    if api_path in ("api", "api/index"):
        if request.method == "POST":
            return _handle_chat()
        return _handle_health()

    index_file = ROOT_DIR / "index.html"
    if index_file.exists():
        return send_from_directory(str(ROOT_DIR), "index.html")

    return _handle_health()