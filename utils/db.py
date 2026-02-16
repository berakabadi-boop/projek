# utils/db.py
import sqlite3
import pandas as pd
from io import StringIO

DB_PATH = "anomaly_detection.db"


def init_db():
    """Initialize database"""
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            jenis TEXT NOT NULL,
            nama_file TEXT NOT NULL,
            data_csv TEXT NOT NULL,
            waktu TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)

    conn.commit()
    conn.close()


def simpan_history(jenis, nama_file, df):
    """Save history to database"""
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    csv_string = df.to_csv(index=False)

    cursor.execute("""
        INSERT INTO history (jenis, nama_file, data_csv)
        VALUES (?, ?, ?)
    """, (jenis, nama_file, csv_string))

    conn.commit()
    conn.close()


def get_history(jenis=None):
    """Get history from database"""
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    if jenis:
        cursor.execute("""
            SELECT id, nama_file, waktu
            FROM history
            WHERE jenis = ?
            ORDER BY waktu DESC
        """, (jenis,))
    else:
        cursor.execute("""
            SELECT id, nama_file, waktu, jenis
            FROM history
            ORDER BY waktu DESC
        """)

    data = cursor.fetchall()
    conn.close()

    return data


def get_history_data_by_id(id):
    """Get specific history data by ID"""
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    cursor.execute("SELECT data_csv FROM history WHERE id = ?", (id,))
    result = cursor.fetchone()
    conn.close()

    if result:
        return result[0]
    return None


def csv_string_to_df(csv_string):
    """Convert CSV string to DataFrame"""
    return pd.read_csv(StringIO(csv_string))


def get_all_data_for_retrain():
    """Get all data with labels for retraining"""
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    cursor.execute("""
        SELECT data_csv FROM history 
        WHERE jenis = 'deteksi'
    """)

    results = cursor.fetchall()
    conn.close()

    dfs = []
    for result in results:
        df = csv_string_to_df(result[0])
        if 'label_anomali' in df.columns:
            dfs.append(df)

    if dfs:
        return pd.concat(dfs, ignore_index=True)
    return pd.DataFrame()


def get_labeled_history():
    """Get labeled history for performance analysis"""
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    cursor.execute("""
        SELECT id, data_csv FROM history 
        WHERE jenis = 'deteksi'
    """)

    results = cursor.fetchall()
    conn.close()

    labeled_data = []
    for id_, csv_str in results:
        df = csv_string_to_df(csv_str)
        if 'label_anomali' in df.columns and 'prediksi_anomali' in df.columns:
            labeled_data.append((id_, df))

    return labeled_data


