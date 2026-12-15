import imaplib
import email
from email.header import decode_header
import time
import requests
import joblib
import re
import torch
import torch.nn.functional as F
import os
import sqlite3
import datetime
from transformers import DistilBertTokenizer, DistilBertForSequenceClassification
import warnings
warnings.filterwarnings('ignore')

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(BASE_DIR, 'email_database_v6_pure.db')

def init_db():
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS processed_emails (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp DATETIME,
            subject TEXT,
            body TEXT,
            raw_text TEXT,
            clean_text TEXT,
            l1_prob REAL,
            l2_prob REAL,
            final_label TEXT,
            is_corrected BOOLEAN DEFAULT 0,
            correct_label TEXT,
            force_l2 BOOLEAN DEFAULT 0
        )
    ''')
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS app_settings (
            key TEXT PRIMARY KEY,
            value TEXT
        )
    ''')
    
    # Try adding force_l2 column if table was created previously without it
    try:
        cursor.execute("ALTER TABLE processed_emails ADD COLUMN force_l2 BOOLEAN DEFAULT 0")
    except sqlite3.OperationalError:
        pass
        
    conn.commit()
    conn.close()

init_db()

def get_settings():
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("CREATE TABLE IF NOT EXISTS app_settings (key TEXT PRIMARY KEY, value TEXT)")
    cursor.execute('SELECT key, value FROM app_settings')
    rows = cursor.fetchall()
    conn.close()
    return {k: v for k, v in rows}

def clean_text_local(text):
    if not isinstance(text, str): return ''
    text = text.lower()
    text = re.sub(r'<[^>]+>', ' ', text)
    text = re.sub(r'http[s]?://\\S+', 'httplink', text)
    text = re.sub(r'\\S+@\\S+', 'emailaddr', text)
    text = re.sub(r'\\b\\d{4}\\b', 'yeartoken', text)
    text = re.sub(r'\\b\\d+\\b', 'numtoken', text)
    text = re.sub(r'[^a-z0-9\\s]', ' ', text)
    return ' '.join(text.split())

print("Đang khởi động não bộ AI (Cascade V6 Pure)...")
device = 'cuda' if torch.cuda.is_available() else 'cpu'

# --- LOAD TEAM V6 ---
print("1. Loading Layer 1 (Tuned Linear SVM)...")
l1_v6 = joblib.load(os.path.join(BASE_DIR, 'models', 'v6_layer1_model_tuned.pkl'))

print("2. Loading Layer 2 (DistilBert V6)...")
model_path_v6 = os.path.join(BASE_DIR, "saved_model_layer2_distilbert_v6")
l2_tok_v6 = DistilBertTokenizer.from_pretrained(model_path_v6)
l2_mod_v6 = DistilBertForSequenceClassification.from_pretrained(model_path_v6).eval().to(device)

print("3. Loading Branch 2 (Inbox Sorter)...")
vectorizer_b2 = joblib.load(os.path.join(BASE_DIR, 'models', 'inbox_sorter_tfidf.pkl'))
model_b2 = joblib.load(os.path.join(BASE_DIR, 'models', 'inbox_sorter_model.pkl'))

def run_pipeline(raw_text):
    clean_text = clean_text_local(raw_text)
    
    # Layer 1 (Dùng clean text)
    l1_prob = l1_v6.predict_proba([clean_text])[0, 1]
    
    is_spam = False
    l2_prob = None
    
    # Logic Routing V6
    if l1_prob >= 0.85:
        is_spam = True
    elif 0.05 <= l1_prob < 0.85:
        # Layer 2 (Dùng raw text)
        inputs = l2_tok_v6([str(raw_text)], padding="max_length", truncation=True, max_length=256, return_tensors="pt").to(device)
        with torch.no_grad():
            o = l2_mod_v6(**inputs)
        l2_prob = F.softmax(o.logits, dim=1)[0, 1].item()
        
        if l2_prob > 0.99:
            is_spam = True
            
    if is_spam:
        return clean_text, l1_prob, l2_prob, "Spam"
    else:
        # Nhánh 2
        v_text = vectorizer_b2.transform([raw_text])
        pred_cat = model_b2.predict(v_text)[0]
        return clean_text, l1_prob, l2_prob, pred_cat

TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "")

def send_telegram(message, chat_id):
    if not chat_id or not TELEGRAM_BOT_TOKEN:
        return
    url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage"
    requests.post(url, json={"chat_id": chat_id, "text": message, "parse_mode": "HTML"})

def process_email(subject, body, chat_id):
    raw_text = f"{subject} {body}"
    
    # Run V6 Pipeline
    clean_text, l1_prob, l2_prob, final_label = run_pipeline(raw_text)
    
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute('''
        INSERT INTO processed_emails (timestamp, subject, body, raw_text, clean_text, l1_prob, l2_prob, final_label)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
    ''', (datetime.datetime.now(), subject, body, raw_text, clean_text, l1_prob, l2_prob, final_label))
    conn.commit()
    conn.close()

    if final_label == "Spam":
        send_telegram(f"🚫 <b>[V6] CẢNH BÁO SPAM!</b>\n\n<b>Tiêu đề:</b> {subject}\n<b>L1 Xác suất:</b> {l1_prob*100:.1f}%", chat_id)
    else:
        send_telegram(f"✅ <b>[V6] THƯ MỚI: {final_label.upper()}</b>\n\n<b>Tiêu đề:</b> {subject}", chat_id)

print("\n🚀 Worker đã sẵn sàng! Đang quét Inbox mỗi 10 giây...")
while True:
    try:
        settings = get_settings()
        gmail_user = settings.get("GMAIL_USER")
        gmail_pwd = settings.get("GMAIL_APP_PASSWORD")
        chat_id = settings.get("TELEGRAM_CHAT_ID")
        
        if not gmail_user or not gmail_pwd:
            print("⏳ Đang chờ cấu hình từ App (Streamlit)...", end='\r')
            time.sleep(10)
            continue
            
        # QUÉT DB XEM CÓ LỆNH "ÉP CHẠY L2" TỪ USER KHÔNG
        conn = sqlite3.connect(DB_PATH)
        cursor = conn.cursor()
        cursor.execute("SELECT id, subject, raw_text, l1_prob FROM processed_emails WHERE force_l2=1 AND l2_prob IS NULL")
        forced_emails = cursor.fetchall()
        for row in forced_emails:
            e_id, subj, raw_t, p1 = row
            print(f"\n🚨 Báo Động: Ép chạy Layer 2 cho thư: {subj}")
            inputs = l2_tok_v6([str(raw_t)], padding="max_length", truncation=True, max_length=256, return_tensors="pt").to(device)
            with torch.no_grad():
                o = l2_mod_v6(**inputs)
            p2 = F.softmax(o.logits, dim=1)[0, 1].item()
            
            is_spam = p2 > 0.99
            if is_spam:
                new_final = "Spam"
            else:
                v_text = vectorizer_b2.transform([raw_t])
                new_final = model_b2.predict(v_text)[0]
                
            cursor.execute("UPDATE processed_emails SET l2_prob=?, final_label=? WHERE id=?", (p2, new_final, e_id))
            conn.commit()
            
            if new_final == "Spam":
                send_telegram(f"🚨 <b>[PHISHING BỊ TÓM TẠI L2]</b>\n\n<b>Tiêu đề:</b> {subj}\n<b>L1 (Bị qua mặt):</b> {p1*100:.1f}%\n<b>L2 (Bắt quả tang):</b> {p2*100:.1f}%", chat_id)
            else:
                send_telegram(f"✅ <b>[ÉP L2 - AN TOÀN]</b>\n\n<b>Tiêu đề:</b> {subj}\n<b>L2 phán quyết:</b> Vẫn là Ham ({p2*100:.1f}% Spam)", chat_id)
        conn.close()
        
        # QUÉT IMAP EMAIL MỚI
        mail = imaplib.IMAP4_SSL("imap.gmail.com")
        mail.login(gmail_user, gmail_pwd)
        mail.select("inbox")
        _, messages = mail.search(None, "UNSEEN")
        for e_id in messages[0].split():
            _, msg_data = mail.fetch(e_id, "(RFC822)")
            for response_part in msg_data:
                if isinstance(response_part, tuple):
                    msg = email.message_from_bytes(response_part[1])
                    subject = decode_header(msg["Subject"])[0][0]
                    if isinstance(subject, bytes): subject = subject.decode(errors="ignore")
                    
                    body = ""
                    if msg.is_multipart():
                        for part in msg.walk():
                            if part.get_content_type() == "text/plain":
                                body = part.get_payload(decode=True).decode(errors="ignore")
                                break
                    else:
                        body = msg.get_payload(decode=True).decode(errors="ignore")
                    
                    print(f"\n📥 Thư mới: {subject}")
                    process_email(subject, body, chat_id)
        mail.logout()
    except Exception as e:
        pass
    time.sleep(10)
