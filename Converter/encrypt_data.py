from cryptography.fernet import Fernet
import pandas as pd
import io
import os
import sys

# Ensure UTF-8 output encoding for console compatibility
if sys.stdout.encoding.lower() != 'utf-8':
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

def encrypt_flight_data(input_file="uav_flight_data.xlsx", output_enc="secure_telemetry.enc", key_file="uav_secret.key"):
    print("[LOCK] Starting UAV Telemetry Encryption...")

    # 1. Generate AES 256 key
    key = Fernet.generate_key()
    with open(key_file, "wb") as kf:
        kf.write(key)
    print(f"[OK] Secret Access Key generated and saved as '{key_file}'")

    # 2. Read raw Excel or CSV flight data
    if input_file.endswith(".csv"):
        df = pd.read_csv(input_file)
    else:
        df = pd.read_excel(input_file)

    csv_buffer = io.StringIO()
    df.to_csv(csv_buffer, index=False)
    original_bytes = csv_buffer.getvalue().encode('utf-8')

    # 3. Encrypt data payload
    fernet = Fernet(key)
    encrypted_bytes = fernet.encrypt(original_bytes)

    # 4. Save encrypted binary file
    with open(output_enc, "wb") as ef:
        ef.write(encrypted_bytes)
        
    print(f"[SUCCESS] Flight telemetry encrypted successfully into '{output_enc}' ({len(encrypted_bytes)} bytes)")

if __name__ == "__main__":
    target_file = "uav_flight_data.xlsx" if os.path.exists("uav_flight_data.xlsx") else "uav_flight_data_sample.csv"
    if os.path.exists(target_file):
        encrypt_flight_data(target_file)
    else:
        print("[WARNING] No telemetry sample file found! Launch app.py to generate or upload Excel telemetry.")