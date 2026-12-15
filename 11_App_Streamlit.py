import streamlit as st
import time
import os
import sqlite3
import requests
import csv

# --- CẤU HÌNH GIAO DIỆN ---
st.set_page_config(page_title="V6 Email AI System", page_icon="🛡️", layout="wide")
st.title("🛡️ Hệ thống Phân Loại Email Thông Minh (V6)")
st.caption("Cascade Architecture: Linear SVM Tuned -> DistilBERT V6 -> Inbox Sorter")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(BASE_DIR, 'email_database_v6_pure.db')

def get_settings():
    if not os.path.exists(DB_PATH): return {}
    try:
        conn = sqlite3.connect(DB_PATH)
        cursor = conn.cursor()
        cursor.execute("CREATE TABLE IF NOT EXISTS app_settings (key TEXT PRIMARY KEY, value TEXT)")
        cursor.execute('SELECT key, value FROM app_settings')
        rows = cursor.fetchall()
        conn.close()
        return {k: v for k, v in rows}
    except Exception: return {}

def save_settings(settings_dict):
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("CREATE TABLE IF NOT EXISTS app_settings (key TEXT PRIMARY KEY, value TEXT)")
    for k, v in settings_dict.items():
        cursor.execute("INSERT OR REPLACE INTO app_settings (key, value) VALUES (?, ?)", (k, v))
    conn.commit()
    conn.close()

def load_emails_from_db():
    if not os.path.exists(DB_PATH): return []
    try:
        conn = sqlite3.connect(DB_PATH)
        cursor = conn.cursor()
        # Thêm cột force_l2
        cursor.execute('SELECT id, timestamp, subject, body, raw_text, l1_prob, l2_prob, final_label, is_corrected, correct_label, force_l2 FROM processed_emails ORDER BY id DESC')
        rows = cursor.fetchall()
        conn.close()
        return rows
    except Exception as e:
        return []

def update_db_correction(email_id, correct_label):
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute('UPDATE processed_emails SET is_corrected=1, correct_label=? WHERE id=?', (correct_label, email_id))
    conn.commit()
    conn.close()
    
def force_layer2(email_id):
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute('UPDATE processed_emails SET force_l2=1 WHERE id=?', (email_id,))
    conn.commit()
    conn.close()

TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "")
def send_telegram_correction(subject, final_label, correct_label, chat_id):
    if not chat_id or not TELEGRAM_BOT_TOKEN: return
    message = f"🔄 <b>ĐÍNH CHÍNH NHÃN</b>\n\n<b>Tiêu đề:</b> {subject}\n<b>AI Phán:</b> {final_label}\n<b>Đúng Phải Là:</b> {correct_label}"
    url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage"
    requests.post(url, json={"chat_id": chat_id, "text": message, "parse_mode": "HTML"})

settings = get_settings()
gmail_user = settings.get("GMAIL_USER")
gmail_pwd = settings.get("GMAIL_APP_PASSWORD")
chat_id = settings.get("TELEGRAM_CHAT_ID", "")

if not gmail_user or not gmail_pwd:
    st.header("⚙️ Cấu hình Hệ thống (Lần đầu tiên)")
    st.info("Vui lòng nhập cấu hình tài khoản để Worker có thể bắt đầu quét mail.")
    with st.form("login_form"):
        new_gmail_user = st.text_input("Tài khoản Gmail (VD: user@gmail.com):", value=gmail_user if gmail_user else "")
        new_gmail_pwd = st.text_input("Mật khẩu ứng dụng (App Password):", value=gmail_pwd if gmail_pwd else "", type="password")
        new_chat_id = st.text_input("Telegram Chat ID (Để nhận thông báo qua Telegram):", value=chat_id)
        
        submitted = st.form_submit_button("Lưu Cấu Hình & Bắt Đầu")
        if submitted:
            if not new_gmail_user or not new_gmail_pwd:
                st.error("Vui lòng nhập ít nhất Gmail và App Password!")
            else:
                save_settings({
                    "GMAIL_USER": new_gmail_user,
                    "GMAIL_APP_PASSWORD": new_gmail_pwd,
                    "TELEGRAM_CHAT_ID": new_chat_id
                })
                st.success("Đã lưu cấu hình! Đang khởi động hệ thống...")
                time.sleep(1)
                st.rerun()
    st.stop()

with st.sidebar:
    st.subheader("👤 Thông tin tài khoản")
    st.write(f"**Email:** {gmail_user}")
    st.write("---")
    st.write("🔧 Hệ thống đang dùng cơ sở dữ liệu mới (v6_pure).")
    if st.button("Đăng xuất / Sửa cấu hình"):
        conn = sqlite3.connect(DB_PATH)
        cursor = conn.cursor()
        cursor.execute("DELETE FROM app_settings")
        conn.commit()
        conn.close()
        st.rerun()

st.header("📥 Live Testing Inbox")

if st.button("🔄 Tải lại thư mới"):
    st.rerun()

emails = load_emails_from_db()
if not emails:
    st.info("Chưa có email nào trong cơ sở dữ liệu. Hãy đợi Worker quét thư mới!")
else:
    for email_data in emails:
        if len(email_data) == 10: # Backward compatibility if force_l2 column is missing in memory
            eid, timestamp, subject, body, raw_text, l1_prob, l2_prob, final_label, is_cor, cor_lbl = email_data
            force_l2_flag = 0
        else:
            eid, timestamp, subject, body, raw_text, l1_prob, l2_prob, final_label, is_cor, cor_lbl, force_l2_flag = email_data
        
        status_emoji = "🚫" if final_label == "Spam" else "✅"
        expander_title = f"{status_emoji} | {timestamp} | {subject}"
        
        with st.expander(expander_title):
            st.markdown(f"**Nội dung:**\n\n{body}")
            if is_cor:
                st.warning(f"Trạng thái: Đã đính chính bởi User thành **{cor_lbl}**")
            
            st.divider()
            st.markdown("### 🔍 Phân tích của AI V6")
            
            # Khung L1
            p1_str = f"{l1_prob*100:.2f}%" if l1_prob is not None else "N/A"
            if l1_prob >= 0.85:
                st.error(f"**Trạm 1 (Linear SVM Tuned):** Khóa sổ Spam ({p1_str} >= 85%)")
            elif l1_prob < 0.05:
                st.success(f"**Trạm 1 (Linear SVM Tuned):** Khóa sổ Ham ({p1_str} < 5%)")
            else:
                st.warning(f"**Trạm 1 (Linear SVM Tuned):** Rơi vào Vùng Xám ({p1_str}). Chuyển Trạm 2!")
            
            # Khung L2
            if force_l2_flag and l2_prob is None:
                st.info("⏳ **Đang đợi Worker chạy Trạm 2 (DistilBERT)... Hãy nhấn nút Tải Lại Thư Mới trong vài giây tới.**")
            elif l2_prob is not None:
                p2_str = f"{l2_prob*100:.2f}%"
                if l2_prob > 0.99:
                    st.error(f"**Trạm 2 (DistilBERT):** Kết án Spam ({p2_str} > 99%)")
                else:
                    st.success(f"**Trạm 2 (DistilBERT):** Cứu vớt thành Ham ({p2_str} <= 99%)")
            else:
                st.info("**Trạm 2 (DistilBERT):** Bỏ qua (Đã xử lý xong ở Trạm 1)")
                
                # Nút ÉP CHẠY L2
                if l1_prob < 0.05:
                    st.caption("Bạn nghi ngờ đây là Phishing giả mạo tinh vi (qua mặt L1)?")
                    if st.button("🚨 Chuyển vào Vùng Xám (Ép chạy L2)", key=f"force_{eid}"):
                        force_layer2(eid)
                        st.success("Đã ném email vào Vùng Xám. Worker đang tiếp nhận...")
                        time.sleep(1)
                        st.rerun()
                
            # Khung Inbox Sorter
            if final_label != "Spam":
                st.info(f"**Trạm 3 (Inbox Sorter):** Xếp vào Tab `{final_label}`")
                
            st.markdown(f"### Kết luận cuối cùng: **{final_label.upper()}**")

            st.divider()
            st.subheader("🛠️ Đính chính (Ghi Log Phản Hồi)")
            new_lbl = st.selectbox("Nhãn đúng phải là:", ["Ham", "Spam", "promotions", "updates", "social_media"], key=f"sel_{eid}")
            if st.button("Lưu Đính Chính", key=f"btn_{eid}"):
                update_db_correction(eid, new_lbl)
                
                # Ghi Log CSV
                log_path = os.path.join(BASE_DIR, 'v6_pure_feedback_log.csv')
                file_exists = os.path.isfile(log_path)
                with open(log_path, 'a', newline='', encoding='utf-8') as f:
                    writer = csv.writer(f)
                    if not file_exists:
                        writer.writerow(['subject', 'body', 'raw_text', 'v6_pred', 'correct_label'])
                    writer.writerow([subject, body, raw_text, final_label, new_lbl])
                
                send_telegram_correction(subject, final_label, new_lbl, chat_id)
                st.success("✅ Đã ghi nhận đính chính vào Database và Log CSV!")
                st.rerun()
