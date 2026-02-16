# utils/page_handlers.py
"""
All page handlers for the application
Separated for better code organization
"""

import streamlit as st
import pandas as pd
import numpy as np
import traceback
import io
import zipfile
import os
from datetime import datetime
from typing import List, Dict

# ===== IMPORT DARI HELPERS.PY =====
from utils.helpers import (
    config,
    FileValidator,
    DataProcessor,
    ModelManager,
    render_statistics,
    render_performance_analysis, logger
)

# ===== IMPORT UTILITIES =====
from utils.parser import proses_transaksi_dengan_harga
from utils.predict import load_model_and_predict
from utils.db import (
    simpan_history,
    get_history,
    get_history_data_by_id,
    csv_string_to_df,
    get_all_data_for_retrain
)
from utils.column_mapper import ColumnMapper




# ===== DATA GENERATOR PAGE =====
# Add this to app.py as a new page handler

def handle_data_generator_page():
    """Handle synthetic data generator page"""
    st.markdown('<div class="main-title">🎲 Synthetic Data Generator</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="sub-text">Generate realistic test data dengan anomaly patterns - Unlimited testing!</div>',
        unsafe_allow_html=True
    )

    # Import
    try:
        from utils.data_generator import (
            DataGenerator, InvoicePDFGenerator,
            generate_test_dataset, generate_test_rekap
        )
    except ImportError as e:
        st.error(f"❌ Error importing data generator: {str(e)}")
        st.info("Install: `pip install reportlab`")
        return

    # Info section
    with st.expander("ℹ️ Tentang Data Generator", expanded=False):
        st.markdown("""
        ### 🎯 Fungsi:

        Generate data sintetis yang **realistis** untuk:
        - ✅ **Testing tanpa batas** - No more data limit!
        - ✅ **Model training** - Generate ratusan/ribuan data labeled
        - ✅ **Edge case testing** - Test berbagai skenario
        - ✅ **Performance testing** - Batch processing validation

        ### 📊 Yang Di-generate:

        **1. Transaction Dataset (CSV)**
        - Detail transaksi item-level
        - Format ML-ready dengan kolom lengkap
        - Include label_anomali (0/1)
        - Include anomaly_type untuk analisis

        **2. REKAP Summary (CSV)**
        - Format grouped by customer
        - Summary per invoice
        - Simulasi REKAP PENJUALAN

        **3. Invoice PDF Files (Optional)**
        - Format persis seperti real invoice
        - Bisa di-parse dengan invoice parser
        - Test end-to-end workflow

        ### 🔍 Realistic Features:

        - ✅ 15+ produk real dari toko besi
        - ✅ 3 tipe customer (Retail, Grosir, Proyek)
        - ✅ 7 payment methods
        - ✅ Price variation (±5%)
        - ✅ Realistic quantity patterns
        - ✅ PPN calculation (10%)

        ### 🚨 Anomaly Types:

        1. **Price High**: Harga 30-50% lebih tinggi
        2. **Price Low**: Harga 20-40% lebih rendah
        3. **Qty Unusual**: Quantity tidak wajar
        4. **Calculation Error**: Salah hitung subtotal
        5. **Normal**: Data normal (no anomaly)
        """)

    st.markdown("---")

    # Configuration
    st.markdown("## ⚙️ Configuration")

    col1, col2, col3 = st.columns(3)

    with col1:
        num_transactions = st.number_input(
            "📊 Number of Transactions",
            min_value=10,
            max_value=1000,
            value=100,
            step=10,
            help="Jumlah transaksi yang akan di-generate"
        )

    with col2:
        anomaly_rate = st.slider(
            "🚨 Anomaly Rate (%)",
            min_value=0,
            max_value=50,
            value=15,
            step=5,
            help="Persentase transaksi yang mengandung anomaly"
        ) / 100

    with col3:
        seed = st.number_input(
            "🌱 Random Seed",
            min_value=0,
            max_value=9999,
            value=42,
            help="Seed untuk reproducibility (same seed = same data)"
        )

    # Date range
    col1, col2 = st.columns(2)

    with col1:
        start_date = st.date_input(
            "📅 Start Date",
            value=datetime.now(),
            help="Tanggal mulai transaksi"
        )

    with col2:
        generate_pdfs = st.checkbox(
            "📄 Generate Invoice PDFs",
            value=False,
            help="Generate PDF files untuk testing parser (akan lebih lama)"
        )

    st.markdown("---")

    # Generate button
    if st.button("🚀 Generate Data", type="primary", use_container_width=True):

        with st.spinner("🎲 Generating synthetic data..."):
            try:
                # Initialize generator
                generator = DataGenerator(seed=seed)

                # Generate dataset
                df_detail = generator.generate_dataset(
                    num_transactions=num_transactions,
                    start_date=datetime.combine(start_date, datetime.min.time()),
                    anomaly_rate=anomaly_rate
                )

                st.success("✅ Dataset generated successfully!")

                # Summary stats
                col1, col2, col3, col4 = st.columns(4)

                with col1:
                    st.metric("Total Items", len(df_detail))

                with col2:
                    unique_invoices = df_detail['nomor_faktur'].nunique()
                    st.metric("Unique Invoices", unique_invoices)

                with col3:
                    anomaly_count = df_detail['label_anomali'].sum()
                    st.metric("Anomalies", anomaly_count)

                with col4:
                    anomaly_pct = (anomaly_count / unique_invoices * 100) if unique_invoices > 0 else 0
                    st.metric("Anomaly Rate", f"{anomaly_pct:.1f}%")

                # Store in session
                st.session_state['generated_detail'] = df_detail

                # Generate REKAP
                df_rekap = generate_test_rekap(df_detail)
                st.session_state['generated_rekap'] = df_rekap

                st.markdown("---")

                # Display data
                tab1, tab2, tab3 = st.tabs(["📊 Detail Dataset", "📋 REKAP Summary", "🔍 Anomaly Analysis"])

                with tab1:
                    st.markdown("### Transaction Detail Dataset (ML-Ready)")
                    st.dataframe(df_detail, use_container_width=True)

                    # Download
                    csv_detail = df_detail.to_csv(index=False).encode('utf-8')
                    st.download_button(
                        "⬇️ Download Detail Dataset (CSV)",
                        data=csv_detail,
                        file_name=f"synthetic_detail_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                        mime="text/csv",
                        use_container_width=True
                    )

                with tab2:
                    st.markdown("### REKAP Summary (Grouped by Invoice)")
                    st.dataframe(df_rekap, use_container_width=True)

                    # Customer distribution
                    st.markdown("#### 👥 Customer Distribution")
                    customer_dist = df_rekap['customer'].value_counts()
                    st.bar_chart(customer_dist)

                    # Download
                    csv_rekap = df_rekap.to_csv(index=False).encode('utf-8')
                    st.download_button(
                        "⬇️ Download REKAP Summary (CSV)",
                        data=csv_rekap,
                        file_name=f"synthetic_rekap_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                        mime="text/csv",
                        use_container_width=True
                    )

                with tab3:
                    st.markdown("### 🔍 Anomaly Analysis")

                    # Anomaly breakdown
                    anomalies = df_detail[df_detail['label_anomali'] == 1]

                    if not anomalies.empty:
                        # By type
                        st.markdown("#### Anomaly Types")
                        anomaly_types = anomalies['anomaly_type'].value_counts()

                        col1, col2 = st.columns([2, 1])
                        with col1:
                            st.bar_chart(anomaly_types)
                        with col2:
                            st.dataframe(
                                pd.DataFrame({
                                    'Type': anomaly_types.index,
                                    'Count': anomaly_types.values
                                }),
                                use_container_width=True,
                                hide_index=True
                            )

                        # Show samples
                        st.markdown("#### 📋 Sample Anomalies")
                        sample_anomalies = anomalies.sample(min(10, len(anomalies)))

                        display_cols = [
                            'nomor_faktur', 'nama_barang', 'jumlah',
                            'harga_satuan', 'total_barang', 'anomaly_type'
                        ]
                        st.dataframe(
                            sample_anomalies[display_cols],
                            use_container_width=True
                        )

                        # Download anomalies only
                        csv_anomalies = anomalies.to_csv(index=False).encode('utf-8')
                        st.download_button(
                            "⬇️ Download Anomalies Only",
                            data=csv_anomalies,
                            file_name=f"synthetic_anomalies_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                            mime="text/csv"
                        )
                    else:
                        st.info("No anomalies in generated dataset")

                # Generate PDFs if requested
                if generate_pdfs:
                    st.markdown("---")
                    st.markdown("## 📄 Generating Invoice PDFs...")

                    try:
                        import os
                        import tempfile
                        import zipfile

                        progress_bar = st.progress(0)
                        status_text = st.empty()

                        pdf_generator = InvoicePDFGenerator()

                        # Group by invoice
                        invoices = df_detail.groupby('nomor_faktur')
                        total_invoices = len(invoices)

                        st.info(f"🔄 Generating {total_invoices} invoice PDFs...")

                        # Store PDFs in memory (no temp files)
                        pdf_dict = {}

                        for idx, (invoice_no, group) in enumerate(invoices):
                            try:
                                # Update progress
                                progress = (idx + 1) / total_invoices
                                progress_bar.progress(progress)
                                status_text.text(f"Processing: {idx + 1}/{total_invoices} - {invoice_no}")

                                # Convert to transaction format
                                transaction = {
                                    'invoice_number': invoice_no,
                                    'date': pd.to_datetime(group['tanggal'].iloc[0]),
                                    'customer': group['customer'].iloc[0],
                                    'items': []
                                }

                                for _, row in group.iterrows():
                                    # Extract qty from nama_barang
                                    nama_parts = row['nama_barang'].rsplit(' ', 1)
                                    nama_bersih = nama_parts[0] if len(nama_parts) > 1 else row['nama_barang']

                                    transaction['items'].append({
                                        'nama_barang': nama_bersih,
                                        'qty': row['jumlah'],
                                        'unit': row.get('unit', 'Pcs'),
                                        'harga_satuan': row['harga_satuan'],
                                        'subtotal': row['total_barang']
                                    })

                                transaction['total_before_ppn'] = group['total_barang'].sum()
                                transaction['ppn'] = transaction['total_before_ppn'] * 0.1
                                transaction['total_after_ppn'] = transaction['total_before_ppn'] * 1.1

                                # Generate PDF
                                pdf_bytes = pdf_generator.generate_invoice_pdf(transaction)
                                pdf_dict[f"{invoice_no}.pdf"] = pdf_bytes

                            except Exception as e:
                                st.warning(f"⚠️ Failed to generate {invoice_no}: {str(e)}")
                                continue

                        progress_bar.empty()
                        status_text.empty()

                        if pdf_dict:
                            st.success(f"✅ Successfully generated {len(pdf_dict)} invoice PDFs!")

                            # Create ZIP file in memory
                            zip_buffer = io.BytesIO()
                            with zipfile.ZipFile(zip_buffer, 'w', zipfile.ZIP_DEFLATED) as zip_file:
                                for filename, pdf_bytes in pdf_dict.items():
                                    zip_file.writestr(filename, pdf_bytes)

                            zip_buffer.seek(0)

                            # Download ZIP
                            st.download_button(
                                "⬇️ Download All Invoice PDFs (ZIP)",
                                data=zip_buffer.getvalue(),
                                file_name=f"synthetic_invoices_{datetime.now().strftime('%Y%m%d_%H%M%S')}.zip",
                                mime="application/zip",
                                use_container_width=True,
                                key="download_pdfs_zip"
                            )
                        else:
                            st.error("❌ No PDFs were generated successfully")

                    except ImportError as e:
                        st.error(f"""
                        ❌ **Missing dependency: {str(e)}**

                        Install reportlab:
                        ```bash
                        pip install reportlab
                        ```
                        """)
                    except Exception as e:
                        st.error(f"❌ Error generating PDFs: {str(e)}")
                        with st.expander("🐛 Error Details"):
                            st.code(traceback.format_exc())

            except Exception as e:
                st.error(f"❌ Error generating data: {str(e)}")
                with st.expander("🐛 Error Details"):
                    st.code(traceback.format_exc())

    # Quick actions if data exists
    if 'generated_detail' in st.session_state:
        st.markdown("---")
        st.markdown("## 🎯 Quick Actions")

        col1, col2, col3 = st.columns(3)

        with col1:
            if st.button("🔍 Test Detection", use_container_width=True):
                st.session_state.navigate_to = "🔍 Deteksi"
                st.rerun()

        with col2:
            if st.button("🧠 Train Model", use_container_width=True):
                st.session_state.navigate_to = "🧠 Pelatihan"
                st.rerun()

        with col3:
            if st.button("🎲 Generate New", use_container_width=True):
                # Clear session
                if 'generated_detail' in st.session_state:
                    del st.session_state['generated_detail']
                if 'generated_rekap' in st.session_state:
                    del st.session_state['generated_rekap']
                st.rerun()

    # Use cases
    st.markdown("---")
    with st.expander("💡 Use Cases & Examples"):
        st.markdown("""
        ### 📚 Common Use Cases:

        **1. Testing Parser (10-20 transactions)**
        ```
        Config:
        - Transactions: 20
        - Anomaly Rate: 15%
        - Generate PDFs: Yes

        Use for:
        - Test invoice parser accuracy
        - Validate workflow end-to-end
        - Check error handling
        ```

        **2. Training Model (100-500 transactions)**
        ```
        Config:
        - Transactions: 200
        - Anomaly Rate: 20%
        - Generate PDFs: No (faster)

        Use for:
        - Train anomaly detection model
        - Test SMOTE handling
        - Validate threshold optimization
        ```

        **3. Performance Testing (500-1000 transactions)**
        ```
        Config:
        - Transactions: 500
        - Anomaly Rate: 10%
        - Generate PDFs: Optional

        Use for:
        - Batch processing validation
        - Performance benchmarking
        - Stress testing system
        ```

        **4. Edge Case Testing (Small dataset with specific anomalies)**
        ```
        Config:
        - Transactions: 50
        - Anomaly Rate: 50%
        - Focus on specific anomaly types

        Use for:
        - Test anomaly detection accuracy
        - Validate different anomaly types
        - Fine-tune model parameters
        ```

        ### 🎯 Recommended Workflow:

        **Phase 1: Development**
        1. Generate 50 transactions (15% anomaly)
        2. Train initial model
        3. Test detection accuracy
        4. Iterate if needed

        **Phase 2: Testing**
        1. Generate 200 transactions (20% anomaly)
        2. Re-train improved model
        3. Validate with separate test set
        4. Check metrics (precision, recall, F1)

        **Phase 3: Production Validation**
        1. Generate 500 transactions (10% anomaly - realistic)
        2. Final model training
        3. Performance testing
        4. Ready for real data!

        ### 💡 Pro Tips:

        - ✅ Use same seed for reproducibility
        - ✅ Start small (50-100) then scale up
        - ✅ Generate PDFs only when testing parser
        - ✅ Mix different anomaly rates
        - ✅ Save generated data untuk comparison
        - ✅ Use separate datasets for train/test
        """)

    # Data catalog
    with st.expander("📦 Product Catalog"):
        st.markdown("""
        ### 🛠️ Products in Generator:

        | Product | Base Price | Unit |
        |---------|-----------|------|
        | HOLLOW 50/100 x 1.7 mm | Rp 255,000 | Bkg |
        | Plat Bordes ASLI 2 mm | Rp 710,000 | Lbr |
        | Besi UNP 200 x 6M | Rp 1,250,000 | Btg |
        | CNP 75 x 6M | Rp 85,000 | Btg |
        | Siku 50x50x6 | Rp 95,000 | Btg |
        | Wiremesh M8 | Rp 250,000 | Lbr |
        | Besi Beton 10mm | Rp 15,000 | Btg |
        | Seng Gelombang | Rp 85,000 | Lbr |
        | Cat Besi Avian | Rp 150,000 | Klg |
        | Paku 5cm | Rp 25,000 | Kg |
        | Mur Baut M12 | Rp 5,000 | Pcs |
        | Plat Strip 3mm | Rp 180,000 | Lbr |
        | Besi WF 150x100 | Rp 980,000 | Btg |
        | Pipa Galvanis 1" | Rp 75,000 | Btg |
        | Kawat Las 2.6mm | Rp 65,000 | Kg |

        **Notes:**
        - Prices have ±5% variation
        - Real products from toko besi
        - Realistic quantities per customer type
        """)






def handle_invoice_transaction_workflow_page():
    """
    Complete workflow: REKAP Transaction → Batch Invoices → Auto-Match → ML-Ready
    """
    st.markdown('<div class="main-title">📄 Invoice & Transaction Parser</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="sub-text">Complete workflow: Parse REKAP → Parse Invoices → Auto-Match → Export ML-Ready</div>',
        unsafe_allow_html=True
    )

    # Check OCR availability
    try:
        from utils.invoice_parser import InvoiceParser, OCR_AVAILABLE
        from utils.transaction_parser import TransactionTableParser, parse_rekap_transaction, match_invoice_with_rekap

        if not OCR_AVAILABLE:
            st.error("""
            ❌ **OCR Libraries belum terinstall!**

            Install dependencies:
            ```bash
            pip install pytesseract pdf2image pillow opencv-python
            ```

            Install Tesseract-OCR:
            - **Windows:** https://github.com/UB-Mannheim/tesseract/wiki
            - **Linux:** `sudo apt-get install tesseract-ocr`
            - **Mac:** `brew install tesseract`
            """)
            return
    except ImportError as e:
        st.error(f"❌ Error importing parsers: {str(e)}")
        return

    # Workflow diagram
    with st.expander("📊 Workflow Overview", expanded=False):
        st.markdown("""
        ### 🔄 Complete Workflow:

        ```
        Step 1: Parse REKAP Transaction Table
        ├─ Upload: REKAP PENJUALAN PDF
        ├─ Extract: Nomor Faktur, Customer, Payment, Total
        └─ Output: Transaction Summary (baseline)

                        ↓

        Step 2: Batch Parse Invoice Details  
        ├─ Upload: Multiple invoice PDF files
        ├─ Extract: Item details per invoice
        └─ Output: Invoice Items Dataset

                        ↓

        Step 3: Auto-Match & Validate
        ├─ Match by Nomor Faktur
        ├─ Cross-validate totals
        ├─ Enrich with customer & payment info
        └─ Output: Complete Dataset

                        ↓

        Step 4: Export ML-Ready Format
        ├─ Format nama_barang + "Nx"
        ├─ Add validation flags
        └─ Ready for Anomaly Detection!
        ```

        **Benefits:**
        - ✅ Complete data (item details + transaction context)
        - ✅ Cross-validation (invoice vs REKAP)
        - ✅ Enriched metadata (customer, payment method)
        - ✅ High accuracy detection
        """)

    # Initialize session state
    if 'rekap_data' not in st.session_state:
        st.session_state.rekap_data = None
    if 'invoice_data' not in st.session_state:
        st.session_state.invoice_data = None
    if 'matched_data' not in st.session_state:
        st.session_state.matched_data = None

    st.markdown("---")

    # ==================== STEP 1: REKAP TRANSACTION ====================
    st.markdown("## 📋 Step 1: Parse REKAP Transaction Table")

    col1, col2 = st.columns([3, 1])

    with col1:
        st.info("""
        **Upload REKAP PENJUALAN PDF:**
        - Format: "REKAP PENJ CV SBMS [DATE].pdf"
        - Contains: Customer groups, invoice numbers, totals
        - This provides the baseline for validation
        """)

        rekap_file = st.file_uploader(
            "Upload REKAP Transaction PDF",
            type=['pdf', 'png', 'jpg'],
            key='rekap_upload',
            help="REKAP PENJUALAN table dengan grouped customers"
        )

    with col2:
        if rekap_file:
            file_size = len(rekap_file.getvalue()) / 1024
            st.metric("File Size", f"{file_size:.1f} KB")

            # ✅ ADD DEBUG MODE CHECKBOX
            debug_rekap = st.checkbox(
                "🐛 Debug Mode (verbose logging)",
                value=False,
                key="debug_rekap_parse",
                help="Enable detailed logging to see why Invoice 0085 is missing"
            )

            if st.button("🔍 Parse REKAP", type="primary", use_container_width=True):
                with st.spinner("📖 Parsing REKAP table..."):
                    try:
                        # ✅ ENABLE DEBUG LOGGING
                        if debug_rekap:
                            import logging
                            logging.getLogger('utils.transaction_parser').setLevel(logging.DEBUG)

                        result = parse_rekap_transaction(
                            rekap_file.getvalue(),
                            rekap_file.name,
                            debug_mode=debug_rekap  # ✅ Pass debug flag
                        )

                        if result['success']:
                            st.session_state.rekap_data = result['data']
                            st.success("✅ REKAP successfully parsed!")

                            # ✅ SHOW SPECIFIC CHECK FOR INVOICE 0085
                            if debug_rekap:
                                st.markdown("### 🔍 Invoice 0085 Check")
                                df = result['data']
                                invoice_0085 = df[df['nomor_faktur'].str.contains('0085', na=False)]

                                if not invoice_0085.empty:
                                    st.success(f"✅ Invoice 0085 FOUND!")
                                    st.dataframe(invoice_0085)
                                else:
                                    st.error("❌ Invoice 0085 NOT FOUND in parsed data")
                                    st.info(f"Total invoices parsed: {len(df)}")

                                    # Show first and last few invoices
                                    st.write("**First 5 invoices:**")
                                    st.write(df['nomor_faktur'].head().tolist())
                                    st.write("**Last 5 invoices:**")
                                    st.write(df['nomor_faktur'].tail().tolist())

                            # Show summary
                            summary = result['summary']
                            col1, col2, col3 = st.columns(3)
                            with col1:
                                st.metric("Total Transactions", summary['total_transactions'])
                            with col2:
                                st.metric("Unique Customers", summary['unique_customers'])
                            with col3:
                                st.metric("Total Amount", f"Rp {summary['total_amount']:,.0f}")

                            # Payment methods breakdown
                            st.markdown("**Payment Methods:**")
                            payment_df = pd.DataFrame(
                                summary['payment_methods'].items(),
                                columns=['Method', 'Count']
                            )
                            st.dataframe(payment_df, use_container_width=True, hide_index=True)

                        else:
                            st.error("❌ Failed to parse REKAP")
                            for error in result['errors']:
                                st.error(f"  - {error}")

                    except Exception as e:
                        st.error(f"❌ Error: {str(e)}")
                        with st.expander("🐛 Details"):
                            st.code(traceback.format_exc())

    # Show REKAP data if available
    if st.session_state.rekap_data is not None:
        with st.expander("📊 Preview REKAP Data", expanded=False):
            st.dataframe(st.session_state.rekap_data, use_container_width=True)

            # Download option
            csv_rekap = st.session_state.rekap_data.to_csv(index=False).encode('utf-8')
            st.download_button(
                "⬇️ Download REKAP CSV",
                data=csv_rekap,
                file_name=f"rekap_parsed_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                mime="text/csv"
            )

    st.markdown("---")

    # ==================== STEP 2: BATCH INVOICE PARSING ====================
    st.markdown("## 📄 Step 2: Batch Parse Invoice Details")

    if st.session_state.rekap_data is None:
        st.warning("⚠️ Please complete Step 1 (Parse REKAP) first")
    else:
        st.success("✅ REKAP data loaded - Ready to parse invoices")

        # Show invoice numbers from REKAP
        invoice_numbers = st.session_state.rekap_data['nomor_faktur'].unique()
        st.info(f"📋 REKAP contains **{len(invoice_numbers)}** invoice numbers")

        with st.expander("🔍 View Invoice Numbers from REKAP"):
            # Display in columns
            cols = st.columns(5)
            for idx, inv_no in enumerate(sorted(invoice_numbers)):
                with cols[idx % 5]:
                    st.caption(inv_no)

        st.markdown("---")

        # Upload invoices
        st.markdown("### 📤 Upload Invoice Files")

        uploaded_invoices = st.file_uploader(
            "Upload Multiple Invoice PDF/Images",
            type=['pdf', 'png', 'jpg', 'jpeg'],
            accept_multiple_files=True,
            key='invoice_batch_upload',
            help="Upload all invoice files - system will extract details"
        )

        if uploaded_invoices:
            st.success(f"✅ {len(uploaded_invoices)} invoice file(s) uploaded")

            # Show uploaded files
            with st.expander("📋 Uploaded Invoice Files"):
                for idx, file in enumerate(uploaded_invoices):
                    file_size = len(file.getvalue()) / 1024
                    st.write(f"{idx + 1}. {file.name} ({file_size:.1f} KB)")

            debug_mode = st.checkbox("🐛 Debug Mode (detailed logging)", value=True)

            # ✅ FIXED: Complete rewrite without nested tabs
            with st.expander("🧪 Test Single File First"):
                test_file_idx = st.selectbox(
                    "Select file to test",
                    range(len(uploaded_invoices)),
                    format_func=lambda x: uploaded_invoices[x].name,
                    key="test_file_selector_unique"
                )

                if test_file_idx is not None and test_file_idx < len(uploaded_invoices):
                    test_file = uploaded_invoices[test_file_idx]

                    if st.button("🔍 Test Parse Single File", use_container_width=True, key="test_parse_btn_unique"):
                        st.info(f"Testing: {test_file.name}")

                        try:
                            parser = InvoiceParser()
                            result = parser.parse_invoice(test_file.getvalue(), test_file.name)

                            # ✅ Display results WITHOUT nested tabs (causes error)
                            st.markdown("---")
                            st.markdown("### 📊 Parse Results")

                            # Metrics
                            col1, col2 = st.columns(2)
                            with col1:
                                success_icon = "✅" if result.get('success', False) else "❌"
                                st.metric("Parse Status", success_icon)
                                st.metric("Items Found", len(result.get('items', [])))
                            with col2:
                                if result.get('header'):
                                    st.markdown("**Header Info:**")
                                    st.json(result['header'])

                            # Errors
                            if result.get('errors'):
                                st.error("**❌ Errors Found:**")
                                for err in result['errors']:
                                    st.write(f"  - {err}")

                            # Items table
                            if result.get('items'):
                                st.markdown("### 📝 Parsed Items")
                                items_df = pd.DataFrame(result['items'])
                                st.dataframe(items_df, use_container_width=True)

                                # Calculate totals
                                total_from_items = sum(item.get('total', 0) for item in result['items'])
                                st.info(f"💰 **Total from items:** Rp {total_from_items:,.0f}")

                                # Validation against header
                                if result.get('header', {}).get('total'):
                                    header_total = result['header']['total']
                                    diff = abs(total_from_items - header_total)
                                    diff_pct = (diff / header_total * 100) if header_total > 0 else 0

                                    if diff_pct < 2:
                                        st.success(f"✅ **Total matches header:** Rp {header_total:,.0f}")
                                    else:
                                        st.warning(
                                            f"⚠️ **Total mismatch:** Items={total_from_items:,.0f} vs Header={header_total:,.0f} (diff: {diff_pct:.1f}%)")
                            else:
                                st.warning("⚠️ No items could be parsed from this file")

                            # Raw text (optional)
                            if result.get('raw_text'):
                                with st.expander("📄 View Raw OCR Text", expanded=False):
                                    st.text_area(
                                        "Extracted Text",
                                        result['raw_text'],
                                        height=400,
                                        disabled=True,
                                        key="test_raw_text_unique"
                                    )

                        except Exception as e:
                            st.error(f"❌ Parse failed: {str(e)}")
                            with st.expander("🐛 Error Details"):
                                st.code(traceback.format_exc())

            st.markdown("---")

            # Parse button - Continue with rest of code...
            col1, col2 = st.columns([3, 1])
            with col1:
                if st.button("🚀 Parse All Invoices", type="primary", use_container_width=True):

                    parser = InvoiceParser()
                    files_to_parse = [(file.getvalue(), file.name) for file in uploaded_invoices]

                    # Progress tracking
                    progress_bar = st.progress(0)
                    status_text = st.empty()

                    def update_progress(current, total):
                        progress = current / total
                        progress_bar.progress(progress)
                        status_text.text(f"Processing: {current}/{total} files...")

                    try:
                        with st.spinner("🔄 Parsing invoices..."):
                            df_parsed, failed_files = parser.batch_parse_invoices(
                                files_to_parse,
                                progress_callback=update_progress
                            )

                        progress_bar.empty()
                        status_text.empty()

                        if not df_parsed.empty:
                            st.session_state.invoice_data = df_parsed

                            st.success(
                                f"✅ Successfully parsed {len(uploaded_invoices) - len(failed_files)}/{len(uploaded_invoices)} files")

                            # Summary
                            col1, col2, col3, col4 = st.columns(4)
                            with col1:
                                st.metric("Total Items", len(df_parsed))
                            with col2:
                                unique_inv = df_parsed['invoice_number'].nunique()
                                st.metric("Unique Invoices", unique_inv)
                            with col3:
                                total_val = df_parsed['total'].sum()
                                st.metric("Total Value", f"Rp {total_val:,.0f}")
                            with col4:
                                st.metric("Failed Files", len(failed_files))

                            # Failed files
                            if failed_files:
                                with st.expander(f"⚠️ {len(failed_files)} Failed Files"):
                                    for failed in failed_files:
                                        st.error(f"**{failed['filename']}**")
                                        for error in failed['errors']:
                                            st.write(f"  - {error}")
                        else:
                            st.error("❌ No data could be parsed")

                    except Exception as e:
                        st.error(f"❌ Error during parsing: {str(e)}")
                        with st.expander("🐛 Details"):
                            st.code(traceback.format_exc())

            with col2:
                st.info("""
                **Settings:**
                - DPI: 300
                - OCR: English
                - Mode: Accurate
                """)

    # Show invoice data if available
    if st.session_state.invoice_data is not None:
        with st.expander("📊 Preview Invoice Data", expanded=False):
            st.dataframe(st.session_state.invoice_data, use_container_width=True)

            # Download option
            csv_invoice = st.session_state.invoice_data.to_csv(index=False).encode('utf-8')
            st.download_button(
                "⬇️ Download Invoice Details CSV",
                data=csv_invoice,
                file_name=f"invoice_details_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                mime="text/csv"
            )

    st.markdown("---")

    # ==================== STEP 3: AUTO-MATCH & VALIDATE ====================
    # FIXED VERSION - Move all diagnostic code INSIDE button handler

    st.markdown("## 🔗 Step 3: Auto-Match & Validate")

    if st.session_state.rekap_data is None or st.session_state.invoice_data is None:
        st.warning("⚠️ Please complete Step 1 and Step 2 first")
    else:
        st.success("✅ Both REKAP and Invoice data available - Ready to match!")

        if st.button("🔗 Auto-Match Data", type="primary", use_container_width=True):
            try:
                with st.spinner("🔄 Matching and validating..."):
                    matched, invoice_only, rekap_only = match_invoice_with_rekap(
                        st.session_state.invoice_data,
                        st.session_state.rekap_data
                    )

                st.session_state.matched_data = matched

                # Show results
                st.markdown("### 📊 Matching Results")

                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("✅ Matched Records", len(matched))
                with col2:
                    st.metric("⚠️ Invoice Only", len(invoice_only))
                with col3:
                    st.metric("⚠️ REKAP Only", len(rekap_only))

                # Validation summary
                if not matched.empty and 'total_match' in matched.columns:
                    st.markdown("### ✅ Validation Summary")

                    total_match_count = matched['total_match'].sum()
                    total_mismatch_count = (~matched['total_match']).sum()

                    col1, col2 = st.columns(2)
                    with col1:
                        st.metric("✅ Total Match", total_match_count)
                    with col2:
                        st.metric("❌ Total Mismatch", total_mismatch_count)

                    # ✅ DIAGNOSTIC ANALYSIS - NOW INSIDE BUTTON HANDLER
                    if 'total_diff_pct' in matched.columns:
                        st.markdown("---")
                        st.markdown("### 🔬 Diagnostic Analysis")

                        # Group by invoice and analyze
                        invoice_analysis = matched.groupby('nomor_faktur_norm').agg({
                            'invoice_total_calculated': 'first',
                            'nilai_faktur': 'first',
                            'total_match': 'first',
                            'total_diff_pct': 'first'
                        }).reset_index()

                        # Calculate PPN ratio
                        invoice_analysis['ppn_ratio'] = (
                                invoice_analysis['nilai_faktur'] / invoice_analysis['invoice_total_calculated']
                        ).round(3)

                        # Categorize
                        invoice_analysis['category'] = pd.cut(
                            invoice_analysis['ppn_ratio'],
                            bins=[0, 1.05, 1.15, 2.0],
                            labels=['Direct Match (~1.0)', 'With PPN (~1.1)', 'Other']
                        )

                        col1, col2, col3 = st.columns(3)

                        with col1:
                            st.markdown("#### Ratio Distribution")
                            ratio_dist = invoice_analysis['category'].value_counts()
                            for cat, count in ratio_dist.items():
                                st.write(f"**{cat}:** {count} invoices")

                        with col2:
                            st.markdown("#### Sample Cases")
                            for cat in invoice_analysis['category'].unique():
                                if cat is not pd.NA:
                                    sample = invoice_analysis[invoice_analysis['category'] == cat].iloc[0]
                                    st.write(f"**{cat}:**")
                                    st.write(f"  Invoice Total: Rp {sample['invoice_total_calculated']:,.0f}")
                                    st.write(f"  REKAP Total: Rp {sample['nilai_faktur']:,.0f}")
                                    st.write(f"  Ratio: {sample['ppn_ratio']:.3f}")
                                    st.write(f"  Diff: {sample['total_diff_pct']:.1f}%")
                                    st.write("")

                        with col3:
                            st.markdown("#### Recommendation")
                            ppn_invoices = (invoice_analysis['category'] == 'With PPN (~1.1)').sum()
                            total_invoices = len(invoice_analysis)

                            if ppn_invoices / total_invoices > 0.8:
                                st.success("""
                                    ✅ **PPN Pattern Detected**

                                    Most invoices show ~10% difference, 
                                    indicating REKAP includes PPN while 
                                    invoice totals are before PPN.

                                    The system will auto-adjust validation.
                                    """)
                            else:
                                st.warning("""
                                    ⚠️ **Mixed Pattern**

                                    Invoices show different patterns.
                                    Manual review recommended for 
                                    mismatched cases.
                                    """)

                        # Detailed breakdown
                        with st.expander("📋 Detailed Breakdown by Invoice"):
                            st.dataframe(
                                invoice_analysis[['nomor_faktur_norm', 'invoice_total_calculated',
                                                  'nilai_faktur', 'ppn_ratio', 'total_diff_pct',
                                                  'total_match', 'category']],
                                use_container_width=True
                            )

                    # Show mismatches
                    if total_mismatch_count > 0:
                        mismatches = matched[~matched['total_match']]

                        with st.expander(f"⚠️ {total_mismatch_count} Mismatched Totals"):
                            display_cols = [
                                'nomor_faktur_norm', 'customer',
                                'invoice_total_calculated', 'nilai_faktur',
                                'total_diff', 'total_diff_pct'
                            ]
                            display_cols = [col for col in display_cols if col in mismatches.columns]

                            st.dataframe(
                                mismatches[display_cols].sort_values('total_diff_pct', ascending=False),
                                use_container_width=True
                            )

                # Show invoice_only
                if not invoice_only.empty:
                    with st.expander(f"📄 {len(invoice_only)} Invoices Not in REKAP"):
                        st.warning("These invoices were parsed but not found in REKAP table")
                        st.dataframe(invoice_only, use_container_width=True)

                # Show rekap_only
                if not rekap_only.empty:
                    with st.expander(f"📋 {len(rekap_only)} REKAP Entries Without Invoice Details"):
                        st.warning("These transactions are in REKAP but invoice files were not uploaded")
                        st.dataframe(rekap_only, use_container_width=True)

            except Exception as e:
                st.error(f"❌ Error during matching: {str(e)}")
                with st.expander("🐛 Details"):
                    st.code(traceback.format_exc())

    # ✅ SHOW MATCHED DATA - NOW OUTSIDE BUTTON (uses session_state)
    if st.session_state.matched_data is not None:
        with st.expander("📊 Preview Matched Data", expanded=False):
            st.dataframe(st.session_state.matched_data, use_container_width=True)


    st.markdown("---")

    # ==================== STEP 4: EXPORT ML-READY ====================
    st.markdown("## 📤 Step 4: Export ML-Ready Format")

    if st.session_state.matched_data is None:
        st.warning("⚠️ Please complete Step 3 (Auto-Match) first")
    else:
        st.success("✅ Matched data available - Ready to export!")

        matched_df = st.session_state.matched_data

        # Format for ML
        parser = InvoiceParser()

        try:
            # Prepare data
            df_ml = parser.format_for_ml(matched_df)

            # Add additional columns from REKAP
            if 'customer' in matched_df.columns:
                df_ml['customer'] = matched_df['customer']
            if 'payment_method' in matched_df.columns:
                df_ml['payment_method'] = matched_df['payment_method']
            if 'total_match' in matched_df.columns:
                df_ml['validation_status'] = matched_df['total_match'].map({True: 'VALID', False: 'MISMATCH'})
            if 'total_diff_pct' in matched_df.columns:
                df_ml['total_diff_pct'] = matched_df['total_diff_pct']

            st.markdown("### 📊 ML-Ready Dataset")
            st.dataframe(df_ml.head(20), use_container_width=True)

            # Summary stats
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Total Records", len(df_ml))
            with col2:
                st.metric("Unique Invoices", df_ml['nomor_faktur'].nunique())
            with col3:
                if 'validation_status' in df_ml.columns:
                    valid_pct = (df_ml['validation_status'] == 'VALID').sum() / len(df_ml) * 100
                    st.metric("Valid %", f"{valid_pct:.1f}%")

            # Download options
            st.markdown("### 📥 Download Options")

            col1, col2, col3 = st.columns(3)

            with col1:
                # Full dataset
                csv_full = df_ml.to_csv(index=False).encode('utf-8')
                st.download_button(
                    "⬇️ Download Full Dataset",
                    data=csv_full,
                    file_name=f"ml_ready_full_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                    mime="text/csv",
                    use_container_width=True
                )

            with col2:
                # Valid only
                if 'validation_status' in df_ml.columns:
                    df_valid = df_ml[df_ml['validation_status'] == 'VALID']
                    csv_valid = df_valid.to_csv(index=False).encode('utf-8')
                    st.download_button(
                        "⬇️ Download Valid Only",
                        data=csv_valid,
                        file_name=f"ml_ready_valid_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                        mime="text/csv",
                        use_container_width=True
                    )

            with col3:
                # Suspicious only
                if 'validation_status' in df_ml.columns:
                    df_suspicious = df_ml[df_ml['validation_status'] == 'MISMATCH']
                    csv_suspicious = df_suspicious.to_csv(index=False).encode('utf-8')
                    st.download_button(
                        "⬇️ Download Suspicious",
                        data=csv_suspicious,
                        file_name=f"suspicious_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                        mime="text/csv",
                        use_container_width=True
                    )

            # Save to history
            st.markdown("---")
            if st.button("💾 Save to History Database", use_container_width=True):
                try:
                    simpan_history("invoice_rekap_workflow", "complete_dataset", df_ml)
                    st.success("✅ Data successfully saved to history!")
                except Exception as e:
                    st.error(f"❌ Error saving: {str(e)}")

            # Next steps
            st.markdown("---")
            st.markdown("### 🎯 Next Steps")

            col1, col2 = st.columns(2)
            with col1:
                st.info("""
                **For Anomaly Detection:**
                1. Download "Valid Only" dataset
                2. Go to **🔍 Deteksi** page
                3. Upload the CSV file
                4. Run anomaly detection
                5. Review suspicious transactions
                """)

                if st.button("🔍 Go to Detection Page", use_container_width=True):
                    st.session_state.navigate_to = "🔍 Deteksi"
                    st.rerun()

            with col2:
                st.info("""
                **For Model Training:**
                1. Add 'label_anomali' column (0/1)
                2. Label suspicious transactions manually
                3. Go to **🧠 Pelatihan** page
                4. Upload labeled dataset
                5. Train improved model
                """)

                if st.button("🧠 Go to Training Page", use_container_width=True):
                    st.session_state.navigate_to = "🧠 Pelatihan"
                    st.rerun()

        except Exception as e:
            st.error(f"❌ Error formatting data: {str(e)}")
            with st.expander("🐛 Details"):
                st.code(traceback.format_exc())

    # Help section
    st.markdown("---")
    with st.expander("❓ Troubleshooting & Best Practices"):
        st.markdown("""
        ### 🔧 Common Issues

        **1. REKAP parsing errors:**
        - Ensure PDF quality is good (not scanned)
        - Check if format matches expected structure
        - Try re-exporting PDF with higher quality

        **2. Invoice parsing errors:**
        - Check individual failed files
        - Verify invoice format consistency
        - Some files may need manual processing

        **3. Matching issues:**
        - Invoice numbers must match exactly
        - Check for typos in invoice numbers
        - Some invoices may be from different dates

        **4. Total mismatches:**
        - Small differences (< 1%) are acceptable (rounding)
        - Large differences need manual review
        - Check if all items were parsed correctly

        ### 💡 Best Practices

        **Workflow Tips:**
        - ✅ Process REKAP first to get baseline
        - ✅ Upload all invoice files for the same date range
        - ✅ Review validation results before export
        - ✅ Save suspicious cases for manual review

        **Data Quality:**
        - ✅ Use high-quality PDF exports (not scans)
        - ✅ Ensure consistent date formats
        - ✅ Verify invoice numbers are complete
        - ✅ Cross-check totals manually for suspicious cases

        **Performance:**
        - ✅ Process 50-100 invoices at a time for optimal speed
        - ✅ Large batches (500+) may take 30-60 minutes
        - ✅ Progress is tracked - don't close browser
        """)





# ===== PARSER PAGE =====
def handle_parser_page_flexible():
    """Handle parser page with flexible column mapping"""
    st.markdown('<div class="main-title">📦 Parser Data Transaksi (Flexible)</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="sub-text">Ekstrak jumlah dari nama barang - Mendukung berbagai format kolom!</div>',
        unsafe_allow_html=True)

    with st.expander("ℹ️ Cara Kerja Parser", expanded=False):
        st.markdown("""
        **Parser akan:**
        1. 📝 Ekstrak **jumlah** dari nama barang (contoh: "besi a 2x" → jumlah=2, nama="besi a")
        2. 💰 Cari **harga satuan** dari file referensi harga
        3. 🧮 Hitung **total seharusnya** = jumlah × harga_satuan
        4. 📊 Bandingkan dengan **total transaksi** aktual
        5. 🚨 Tandai transaksi **mencurigakan**

        **✨ Fitur Baru:**
        - ✅ **Auto-detect nama kolom** (nama_barang, Nama, Produk, Item, dll)
        - ✅ **Manual mapping** jika auto-detect gagal
        - ✅ **Urutan kolom bebas** - tidak perlu sesuai contoh
        - ✅ **Kolom tambahan** (alamat, kategori, dll) **diperbolehkan**
        """)

    st.subheader("📁 Upload Data")

    col1, col2 = st.columns(2)

    with col1:
        file_transaksi = st.file_uploader(
            "📄 File Transaksi Mentah",
            type=["csv", "xlsx"],
            key="transaksi_flex",
            help="File dengan data transaksi - nama kolom flexible!"
        )

        if file_transaksi:
            st.caption("✅ File transaksi berhasil diupload")

    with col2:
        file_harga = st.file_uploader(
            "💰 File Harga Referensi",
            type=["csv"],
            key="harga_flex",
            help="File dengan daftar harga - nama kolom flexible!"
        )

        if file_harga:
            st.caption("✅ File harga berhasil diupload")

    if file_transaksi and file_harga:
        if not (FileValidator.validate_file_size(file_transaksi) and
                FileValidator.validate_file_size(file_harga) and
                FileValidator.validate_file_extension(file_transaksi, ["csv", "xlsx"]) and
                FileValidator.validate_file_extension(file_harga, ["csv"])):
            return

        try:
            with st.spinner("📖 Memuat data..."):
                if file_transaksi.name.endswith(".xlsx"):
                    df_transaksi_raw = DataProcessor.load_excel_file(file_transaksi)
                else:
                    df_transaksi_raw = DataProcessor.load_csv_file(file_transaksi)

                df_harga_raw = DataProcessor.load_csv_file(file_harga)

            if df_transaksi_raw is None or df_harga_raw is None:
                return

            # Show preview
            with st.expander("👀 Preview Data Mentah"):
                col1, col2 = st.columns(2)
                with col1:
                    st.markdown("**File Transaksi:**")
                    st.dataframe(df_transaksi_raw.head())
                    st.caption(f"Kolom: {', '.join(df_transaksi_raw.columns)}")
                with col2:
                    st.markdown("**File Harga:**")
                    st.dataframe(df_harga_raw.head())
                    st.caption(f"Kolom: {', '.join(df_harga_raw.columns)}")

            st.markdown("---")

            # FLEXIBLE COLUMN MAPPING for Transaksi
            st.markdown("### 🔄 Mapping Kolom File Transaksi")

            mapping_transaksi = ColumnMapper.render_mapping_interface(
                df_transaksi_raw,
                required_cols=['nama_barang', 'total_transaksi'],
                optional_cols=['tanggal'],
                file_label="File Transaksi"
            )

            if not mapping_transaksi:
                st.warning("⚠️ Silakan lengkapi mapping untuk File Transaksi")
                return

            st.markdown("---")

            # FLEXIBLE COLUMN MAPPING for Harga
            st.markdown("### 🔄 Mapping Kolom File Harga")

            mapping_harga = ColumnMapper.render_mapping_interface(
                df_harga_raw,
                required_cols=['nama_barang', 'harga_satuan'],
                optional_cols=[],
                file_label="File Harga Referensi"
            )

            if not mapping_harga:
                st.warning("⚠️ Silakan lengkapi mapping untuk File Harga")
                return

            st.markdown("---")

            # Apply mappings
            df_transaksi = ColumnMapper.apply_mapping(df_transaksi_raw, mapping_transaksi)
            df_harga = ColumnMapper.apply_mapping(df_harga_raw, mapping_harga)

            # Show mapped preview
            with st.expander("✅ Preview Data Setelah Mapping"):
                col1, col2 = st.columns(2)
                with col1:
                    st.markdown("**Transaksi (Mapped):**")
                    st.dataframe(df_transaksi.head())
                with col2:
                    st.markdown("**Harga (Mapped):**")
                    st.dataframe(df_harga.head())

            # Process button
            if st.button("🚀 Proses Sekarang", use_container_width=True, type="primary"):
                try:
                    with st.spinner("⚙️ Memproses data..."):
                        df_ml = proses_transaksi_dengan_harga(df_transaksi, df_harga)

                    st.success("✅ Data berhasil diproses!")

                    col1, col2, col3, col4 = st.columns(4)
                    with col1:
                        st.metric("Total Transaksi", len(df_ml))
                    with col2:
                        if 'harga_ditemukan' in df_ml.columns:
                            found_count = df_ml['harga_ditemukan'].sum()
                            st.metric("Harga Ditemukan", f"{found_count}/{len(df_ml)}")
                        else:
                            st.metric("Harga Ditemukan", "N/A")
                    with col3:
                        if 'flag_mencurigakan' in df_ml.columns:
                            flag_count = df_ml['flag_mencurigakan'].sum()
                            st.metric("⚠️ Mencurigakan", flag_count)
                        else:
                            st.metric("⚠️ Mencurigakan", "N/A")
                    with col4:
                        if 'persentase_selisih' in df_ml.columns:
                            avg_selisih = df_ml['persentase_selisih'].mean()
                            st.metric("Rata-rata Selisih", f"{avg_selisih:.1f}%")
                        else:
                            st.metric("Rata-rata Selisih", "N/A")

                    with st.expander("📊 Data Hasil Proses", expanded=True):
                        st.dataframe(df_ml)

                    render_statistics(df_ml)

                    if "flag_mencurigakan" in df_ml.columns:
                        flagged = df_ml[df_ml["flag_mencurigakan"] == True]
                        if not flagged.empty:
                            st.warning(f"🚨 Ditemukan {len(flagged)} transaksi mencurigakan")
                            with st.expander("🔍 Detail Transaksi Mencurigakan"):
                                display_cols = []
                                possible_cols = ['nama_barang_bersih', 'jumlah', 'harga_satuan',
                                                 'total_barang', 'total_transaksi', 'selisih_harga',
                                                 'persentase_selisih', 'harga_ditemukan']
                                for col in possible_cols:
                                    if col in flagged.columns:
                                        display_cols.append(col)

                                if display_cols:
                                    st.dataframe(flagged[display_cols])
                                else:
                                    st.dataframe(flagged)

                                st.markdown("**Penyebab:**")
                                if 'harga_ditemukan' in flagged.columns:
                                    not_found = (~flagged['harga_ditemukan']).sum()
                                    if not_found > 0:
                                        st.write(f"- 🔍 {not_found} produk tidak ditemukan di daftar harga")

                                if 'persentase_selisih' in flagged.columns:
                                    high_diff = (abs(flagged['persentase_selisih']) > 20).sum()
                                    if high_diff > 0:
                                        st.write(f"- 💰 {high_diff} transaksi dengan selisih harga > 20%")

                    try:
                        simpan_history("parser", file_transaksi.name, df_ml)
                        st.success("💾 Data berhasil disimpan ke riwayat")
                    except Exception as e:
                        st.warning(f"⚠️ Gagal menyimpan ke riwayat: {str(e)}")

                    csv = df_ml.to_csv(index=False).encode("utf-8")
                    st.download_button(
                        "⬇️ Download Data ML-Ready",
                        data=csv,
                        file_name=f"data_ml_ready_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                        mime="text/csv",
                        use_container_width=True
                    )

                except Exception as e:
                    logger.error(f"Processing error: {str(e)}")
                    st.error(f"❌ Gagal memproses data: {str(e)}")
                    with st.expander("🐛 Detail Error"):
                        st.code(traceback.format_exc())

        except Exception as e:
            logger.error(f"File loading error: {str(e)}")
            st.error(f"❌ Gagal memuat file: {str(e)}")

    else:
        st.info("📋 Silakan upload kedua file untuk mulai memproses data")

        with st.expander("❓ Format File yang Diperlukan"):
            st.markdown("""
            ### ✨ Versi Flexible - Nama Kolom Bebas!

            **File Transaksi:**
            - Wajib ada kolom untuk: **nama barang** dan **total transaksi**
            - Nama kolom bisa: `nama`, `nama_barang`, `produk`, `item`, dll
            - Boleh ada kolom tambahan: `alamat`, `kategori`, `keterangan`, dll
            - Urutan kolom bebas!

            **Contoh yang Diterima:**
            ```
            Nama | Total | Tanggal | Alamat
            besi a 2x | 40000 | 02-09-25 | Jakarta

            Produk | Harga | Kategori
            semen 5x | 100000 | Bangunan

            Item | Nominal | Keterangan
            cat 3x | 150000 | Urgent
            ```

            **File Harga Referensi:**
            - Wajib ada kolom untuk: **nama barang** dan **harga satuan**
            - Nama kolom bisa: `nama`, `produk`, `harga`, `price`, dll

            **Contoh yang Diterima:**
            ```
            Nama | Harga
            besi a | 20000

            Produk | Price
            semen | 20000

            Item | Unit_Price
            cat | 50000
            ```

            **Sistem akan otomatis mendeteksi kolom yang sesuai!**
            """)


# ===== DETECTION PAGE =====
def handle_detection_page_flexible():
    """Handle detection page with flexible column mapping"""
    st.markdown('<div class="main-title">🔍 Deteksi Anomali (Flexible)</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-text">Upload data ML-ready - Nama kolom flexible!</div>',
                unsafe_allow_html=True)

    if not ModelManager.check_model_exists():
        st.error("❌ Model belum tersedia! Silakan latih model terlebih dahulu di halaman Pelatihan.")

        if st.button("🧠 Buka Halaman Pelatihan", type="primary"):
            st.session_state.navigate_to = "🧠 Pelatihan"
            st.rerun()
        return

    file_ml = st.file_uploader(
        "📤 Upload File Data ML-Ready (CSV)",
        type=["csv"],
        key="mlfile_flex",
        help="Upload file hasil proses parser - nama kolom flexible!"
    )

    if file_ml:
        if not (FileValidator.validate_file_size(file_ml) and
                FileValidator.validate_file_extension(file_ml, ["csv"])):
            return

        df_raw = DataProcessor.load_csv_file(file_ml)
        if df_raw is None:
            return

        with st.expander("👀 Preview Data Mentah"):
            st.dataframe(df_raw.head())
            st.caption(f"Kolom: {', '.join(df_raw.columns)}")

        st.markdown("---")

        # FLEXIBLE COLUMN MAPPING
        st.markdown("### 🔄 Mapping Kolom untuk Deteksi")

        required_features = ['jumlah', 'harga_satuan', 'total_barang', 'total_transaksi']
        optional_features = ['tanggal']

        mapping = ColumnMapper.render_mapping_interface(
            df_raw,
            required_cols=required_features,
            optional_cols=optional_features,
            file_label="File ML-Ready"
        )

        if not mapping:
            st.warning("⚠️ Silakan lengkapi mapping kolom")
            return

        # Apply mapping
        df = ColumnMapper.apply_mapping(df_raw, mapping)

        # Process tanggal if available
        if 'tanggal' in df.columns:
            try:
                df['tanggal'] = pd.to_datetime(df['tanggal'], errors='coerce')
                df['tanggal_ordinal'] = df['tanggal'].apply(
                    lambda x: x.toordinal() if pd.notnull(x) else 0
                )
                required_features.append('tanggal_ordinal')
            except Exception as e:
                st.warning(f"⚠️ Error memproses kolom tanggal: {str(e)}")

        with st.expander("✅ Preview Data Setelah Mapping"):
            st.dataframe(df.head())

        st.markdown("---")

        st.subheader("⚙️ Pengaturan Deteksi")

        threshold_path = "model/optimal_threshold.npy"
        if os.path.exists(threshold_path):
            optimal_threshold = float(np.load(threshold_path))
            default_threshold = optimal_threshold
            st.success(f"✅ Menggunakan threshold optimal dari pelatihan: **{optimal_threshold:.3f}**")

            with st.expander("ℹ️ Tentang Threshold"):
                st.markdown(f"""
                **Threshold Optimal: {optimal_threshold:.3f}**

                Threshold ini ditemukan melalui pencarian otomatis saat pelatihan untuk 
                memaksimalkan F1-Score.

                - Threshold **lebih rendah** → Lebih sensitif, lebih banyak anomali terdeteksi
                - Threshold **lebih tinggi** → Lebih ketat, hanya anomali jelas yang terdeteksi

                **Rekomendasi:**
                - Gunakan threshold optimal untuk hasil terbaik
                - Sesuaikan manual jika perlu analisis khusus
                """)
        else:
            default_threshold = 0.5
            st.info("💡 Threshold optimal belum tersedia, menggunakan default: 0.5")

        threshold = st.slider(
            "🎯 Threshold Anomali (Manual Override)",
            min_value=0.3,
            max_value=0.9,
            value=default_threshold,
            step=0.02,
            help="Override threshold jika diperlukan (semakin rendah semakin sensitif)"
        )

        if os.path.exists(threshold_path) and abs(threshold - optimal_threshold) > 0.05:
            st.warning(f"⚠️ Threshold manual ({threshold:.2f}) berbeda dari optimal ({optimal_threshold:.2f})")

        if st.button("🧠 Jalankan Deteksi", use_container_width=True, type="primary"):
            try:
                with st.spinner("🔍 Mendeteksi anomali..."):
                    pred, prob = load_model_and_predict(df, required_features)

                pred_custom = (prob > threshold).astype(int)

                df['prediksi_anomali'] = pred_custom
                df['probabilitas'] = prob

                df['confidence_level'] = np.select(
                    [prob > 0.85, prob > 0.70, prob > 0.50, prob > 0.30],
                    ['Sangat Tinggi', 'Tinggi', 'Sedang', 'Rendah'],
                    default='Sangat Rendah'
                )

                st.success("✅ Deteksi selesai!")

                anomaly_count = df['prediksi_anomali'].sum()
                total_count = len(df)
                anomaly_rate = (anomaly_count / total_count) * 100

                col1, col2, col3, col4 = st.columns(4)
                with col1:
                    st.metric("Total Transaksi", total_count)
                with col2:
                    st.metric("Anomali Terdeteksi", anomaly_count)
                with col3:
                    st.metric("Tingkat Anomali", f"{anomaly_rate:.1f}%")
                with col4:
                    if anomaly_count > 0:
                        avg_prob = df[df['prediksi_anomali'] == 1]['probabilitas'].mean()
                        st.metric("Avg Prob Anomali", f"{avg_prob:.2f}")
                    else:
                        st.metric("Avg Prob Anomali", "N/A")

                if anomaly_count > 0:
                    st.markdown("#### 📊 Distribusi Confidence Level")
                    conf_dist = df[df['prediksi_anomali'] == 1]['confidence_level'].value_counts()

                    cols = st.columns(len(conf_dist))
                    for idx, (level, count) in enumerate(conf_dist.items()):
                        with cols[idx]:
                            st.metric(level, count)

                with st.expander("📊 Hasil Deteksi Lengkap", expanded=True):
                    st.dataframe(df)

                if anomaly_count > 0:
                    anomalies = df[df['prediksi_anomali'] == 1].sort_values('probabilitas', ascending=False)

                    with st.expander(f"🚨 {anomaly_count} Transaksi Anomali", expanded=False):
                        confidence_filter = st.multiselect(
                            "Filter by Confidence Level",
                            options=anomalies['confidence_level'].unique(),
                            default=anomalies['confidence_level'].unique()
                        )

                        filtered_anomalies = anomalies[anomalies['confidence_level'].isin(confidence_filter)]

                        display_cols = []
                        possible_cols = ['nama_barang_bersih', 'jumlah', 'harga_satuan',
                                         'total_barang', 'total_transaksi', 'selisih_harga',
                                         'persentase_selisih', 'probabilitas', 'confidence_level']
                        for col in possible_cols:
                            if col in filtered_anomalies.columns:
                                display_cols.append(col)

                        if display_cols:
                            st.dataframe(filtered_anomalies[display_cols])
                        else:
                            st.dataframe(filtered_anomalies)

                        st.caption(f"Menampilkan {len(filtered_anomalies)} dari {len(anomalies)} anomali")

                if 'label_anomali' in df.columns:
                    st.markdown("### 📈 Evaluasi Model")
                    try:
                        from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score

                        report = classification_report(
                            df['label_anomali'],
                            df['prediksi_anomali'],
                            output_dict=True,
                            zero_division=0
                        )

                        col1, col2 = st.columns(2)

                        with col1:
                            st.markdown("#### Confusion Matrix")
                            conf_matrix = confusion_matrix(df['label_anomali'], df['prediksi_anomali'])
                            conf_df = pd.DataFrame(
                                conf_matrix,
                                index=['Actual Normal', 'Actual Anomali'],
                                columns=['Pred Normal', 'Pred Anomali']
                            )
                            st.dataframe(conf_df)

                        with col2:
                            st.markdown("#### Metrics Summary")
                            st.metric("Accuracy", f"{report['accuracy']:.3f}")
                            st.metric("Precision (Anomali)", f"{report['1']['precision']:.3f}")
                            st.metric("Recall (Anomali)", f"{report['1']['recall']:.3f}")
                            st.metric("F1-Score (Anomali)", f"{report['1']['f1-score']:.3f}")

                            try:
                                roc_auc = roc_auc_score(df['label_anomali'], df['probabilitas'])
                                st.metric("ROC-AUC", f"{roc_auc:.3f}")
                            except:
                                pass

                        with st.expander("📋 Full Classification Report"):
                            report_df = pd.DataFrame(report).transpose().round(3)
                            st.dataframe(report_df)

                    except Exception as e:
                        st.warning(f"⚠️ Gagal membuat evaluasi: {str(e)}")

                try:
                    simpan_history("deteksi", file_ml.name, df)
                    st.success("💾 Hasil berhasil disimpan ke riwayat")
                except Exception as e:
                    st.warning(f"⚠️ Gagal menyimpan ke riwayat: {str(e)}")

                csv = df.to_csv(index=False).encode('utf-8')
                st.download_button(
                    "⬇️ Download Hasil Deteksi",
                    data=csv,
                    file_name=f"hasil_deteksi_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                    mime='text/csv',
                    use_container_width=True
                )

            except Exception as e:
                logger.error(f"Detection error: {str(e)}")
                st.error(f"❌ Gagal menjalankan deteksi: {str(e)}")
                with st.expander("🐛 Detail Error"):
                    st.code(traceback.format_exc())

    else:
        st.info("📋 Silakan upload file data ML-ready untuk mulai deteksi")

        with st.expander("❓ Bantuan"):
            st.markdown("""
            **Format File Data ML-Ready (Flexible):**
            - File hasil proses dari halaman Parser
            - Format: CSV
            - **Nama kolom flexible** - sistem akan auto-detect
            - Kolom yang diperlukan (bisa berbagai nama):
              - Jumlah: `jumlah`, `qty`, `quantity`, `jml`
              - Harga Satuan: `harga_satuan`, `harga`, `price`, `unit_price`
              - Total Barang: `total_barang`, `subtotal`
              - Total Transaksi: `total_transaksi`, `total`, `amount`
            - Opsional: tanggal untuk fitur temporal

            **Tips Penggunaan Threshold:**
            - **0.3-0.5**: Sensitif, cocok untuk eksplorasi awal
            - **0.5-0.7**: Balanced, rekomendasi umum
            - **0.7-0.9**: Ketat, hanya anomali jelas
            """)


# ===== TRAINING PAGE =====
def handle_training_page_flexible():
    """Handle training page with flexible column mapping"""
    st.markdown('<div class="main-title">🧠 Pelatihan Model (Flexible)</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-text">Latih model deteksi anomali - Nama kolom flexible!</div>',
                unsafe_allow_html=True)

    if ModelManager.check_model_exists():
        st.success("✅ Model saat ini tersedia")
        if st.button("🗑️ Hapus Model Lama", help="Hapus model untuk melatih dari awal"):
            try:
                os.remove(config.MODEL_PATH)
                os.remove(config.SCALER_MEAN_PATH)
                os.remove(config.SCALER_SCALE_PATH)
                if os.path.exists("model/optimal_threshold.npy"):
                    os.remove("model/optimal_threshold.npy")
                if os.path.exists("model/feature_names.npy"):
                    os.remove("model/feature_names.npy")
                st.success("✅ Model lama berhasil dihapus")
                st.rerun()
            except Exception as e:
                st.error(f"❌ Gagal menghapus model: {str(e)}")
    else:
        st.info("ℹ️ Belum ada model yang tersedia")

    st.markdown("---")

    st.subheader("📁 Data Pelatihan")

    use_smote = st.checkbox(
        "🔄 Gunakan SMOTE untuk handling imbalance",
        value=True,
        help="SMOTE akan membuat synthetic samples untuk kelas minoritas"
    )

    file_latih = st.file_uploader(
        "Upload Data Pelatihan (CSV)",
        type=["csv"],
        help="File harus memiliki kolom label (0=normal, 1=anomali) - nama kolom flexible!"
    )

    if file_latih:
        if not FileValidator.validate_file_size(file_latih):
            return

        df_latih_raw = DataProcessor.load_csv_file(file_latih)
        if df_latih_raw is None:
            return

        with st.expander("👀 Preview Data Mentah"):
            st.dataframe(df_latih_raw.head())
            st.caption(f"Kolom: {', '.join(df_latih_raw.columns)}")

        st.markdown("---")

        # FLEXIBLE COLUMN MAPPING
        st.markdown("### 🔄 Mapping Kolom untuk Pelatihan")

        required_cols = ['jumlah', 'harga_satuan', 'total_barang', 'total_transaksi', 'label_anomali']
        optional_cols = ['tanggal']

        mapping = ColumnMapper.render_mapping_interface(
            df_latih_raw,
            required_cols=required_cols,
            optional_cols=optional_cols,
            file_label="File Pelatihan"
        )

        if not mapping:
            st.warning("⚠️ Silakan lengkapi mapping kolom")
            return

        # Apply mapping
        df_latih = ColumnMapper.apply_mapping(df_latih_raw, mapping)

        # Validate label_anomali
        unique_labels = df_latih['label_anomali'].unique()
        if not all(label in [0, 1] for label in unique_labels):
            st.error("❌ Kolom 'label_anomali' harus berisi nilai 0 atau 1")
            st.info(f"💡 Nilai yang ditemukan: {unique_labels}")
            return

        st.success("✅ Data pelatihan berhasil dimuat")

        col1, col2 = st.columns(2)
        with col1:
            st.metric("Total Data", len(df_latih))
            label_counts = df_latih['label_anomali'].value_counts()
            st.metric("Data Normal", label_counts.get(0, 0))
            st.metric("Data Anomali", label_counts.get(1, 0))

        with col2:
            with st.expander("📄 Pratinjau Data (Mapped)"):
                st.dataframe(df_latih.head())

        features = config.FEATURE_COLUMNS.copy()

        if 'tanggal' in df_latih.columns:
            try:
                df_latih['tanggal'] = pd.to_datetime(df_latih['tanggal'], errors='coerce')
                df_latih['tanggal_ordinal'] = df_latih['tanggal'].apply(
                    lambda x: x.toordinal() if pd.notnull(x) else 0
                )
                features.append('tanggal_ordinal')
            except Exception as e:
                st.warning(f"⚠️ Error memproses kolom tanggal: {str(e)}")

        if st.button("🚀 Mulai Pelatihan", use_container_width=True, type="primary"):
            if ModelManager.train_model_from_data(df_latih, features, use_smote):
                st.balloons()
                st.success("🎉 Model berhasil dilatih dan disimpan!")
            else:
                st.error("❌ Pelatihan gagal. Silakan periksa log untuk detail.")

    else:
        st.info("📋 Silakan upload file data pelatihan")

        with st.expander("❓ Format Data Pelatihan"):
            st.markdown("""
            **Format yang diperlukan (Flexible):**
            - File CSV dengan data transaksi
            - **Nama kolom flexible** - sistem akan auto-detect
            - Kolom yang diperlukan (bisa berbagai nama):
              - Jumlah: `jumlah`, `qty`, `quantity`
              - Harga Satuan: `harga_satuan`, `harga`, `price`
              - Total Barang: `total_barang`, `subtotal`
              - Total Transaksi: `total_transaksi`, `total`
              - **Label**: `label_anomali`, `label`, `anomaly`, `status`
                - Nilai: 0 (transaksi normal) atau 1 (transaksi anomali)
            - Opsional: tanggal untuk fitur temporal
            - Minimal 100 data untuk pelatihan yang baik
            - Disarankan memiliki proporsi seimbang antara kelas normal dan anomali

            **Tips untuk data yang imbalance:**
            - Aktifkan opsi SMOTE untuk membuat synthetic samples
            - Model akan otomatis menggunakan class weights
            - Threshold optimal akan dicari secara otomatis
            """)

    st.markdown("---")
    st.subheader("🔄 Pelatihan Ulang dari Riwayat")
    st.caption("Gunakan data berlabel dari riwayat deteksi untuk meningkatkan model")

    if st.button("📊 Analisis Data Riwayat"):
        try:
            df_history = get_all_data_for_retrain()

            if df_history.empty:
                st.warning("⚠️ Tidak ada data berlabel di riwayat")
            else:
                st.success(f"✅ Ditemukan {len(df_history)} data berlabel")

                label_dist = df_history['label_anomali'].value_counts()
                col1, col2, col3 = st.columns(3)

                with col1:
                    st.metric("Total Data", len(df_history))
                with col2:
                    st.metric("Data Normal", label_dist.get(0, 0))
                with col3:
                    st.metric("Data Anomali", label_dist.get(1, 0))

                if len(df_history) >= 50 and all(c > 5 for c in label_dist.values()):
                    use_smote_retrain = st.checkbox(
                        "🔄 Gunakan SMOTE untuk retraining",
                        value=True,
                        key="retrain_smote"
                    )

                    if st.button("🚀 Latih Ulang Model"):
                        features = config.FEATURE_COLUMNS.copy()
                        if 'tanggal_ordinal' in df_history.columns:
                            features.append('tanggal_ordinal')
                        elif 'tanggal' in df_history.columns:
                            df_history['tanggal'] = pd.to_datetime(df_history['tanggal'], errors='coerce')
                            df_history['tanggal_ordinal'] = df_history['tanggal'].apply(
                                lambda x: x.toordinal() if pd.notnull(x) else 0
                            )
                            features.append('tanggal_ordinal')

                        if ModelManager.train_model_from_data(df_history, features, use_smote_retrain):
                            st.balloons()
                            st.success("🎉 Model berhasil dilatih ulang!")
                else:
                    st.warning(
                        "⚠️ Data tidak cukup untuk pelatihan ulang (minimal 50 data dengan minimal 5 sample per kelas)")

        except Exception as e:
            logger.error(f"History analysis error: {str(e)}")
            st.error(f"❌ Error analisis riwayat: {str(e)}")


# ===== HISTORY PAGE =====
def handle_history_page():
    """Handle history page"""
    st.markdown('<div class="main-title">🕘 Riwayat Proses</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-text">Kelola dan pantau riwayat pemrosesan data.</div>',
                unsafe_allow_html=True)

    col1, col2 = st.columns([2, 1])
    with col1:
        jenis_filter = st.selectbox(
            "🔍 Filter Tipe Proses",
            ["Semua", "parser", "deteksi"],
            help="Filter riwayat berdasarkan tipe proses"
        )

    with col2:
        show_count = st.number_input("📊 Tampilkan", min_value=10, max_value=100, value=20, step=10)

    jenis = None if jenis_filter == "Semua" else jenis_filter

    try:
        data = get_history(jenis)
        if not data:
            st.info("📝 Belum ada riwayat tersimpan")
            return

        if jenis:
            columns = ["ID", "Nama File", "Waktu"]
        else:
            columns = ["ID", "Nama File", "Waktu", "Jenis"]

        df_history = pd.DataFrame(data, columns=columns)
        df_history = df_history.head(show_count)

        st.dataframe(df_history, use_container_width=True)
        st.caption(f"Menampilkan {len(df_history)} dari {len(data)} total riwayat")

        st.markdown("---")
        st.subheader("📋 Operasi Data")

        col1, col2 = st.columns(2)
        with col1:
            selected_id = st.selectbox(
                "🆔 Pilih ID Riwayat",
                options=df_history["ID"].tolist(),
                help="Pilih ID untuk melihat atau mengunduh data"
            )

        with col2:
            st.write("")
            st.write("")

            col2_1, col2_2 = st.columns(2)
            with col2_1:
                view_button = st.button("👁️ Lihat Data", use_container_width=True)
            with col2_2:
                csv_str = get_history_data_by_id(selected_id) if selected_id else None
                if csv_str:
                    st.download_button(
                        "⬇️ Download",
                        data=csv_str,
                        file_name=f"data_{selected_id}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                        mime="text/csv",
                        use_container_width=True
                    )
                else:
                    st.button("⬇️ Download", disabled=True, use_container_width=True)

        if view_button and selected_id:
            try:
                csv_str = get_history_data_by_id(selected_id)
                if csv_str:
                    df_view = csv_string_to_df(csv_str)
                    st.success(f"✅ Data ID {selected_id} berhasil dimuat")

                    col1, col2, col3 = st.columns(3)
                    with col1:
                        st.metric("Total Baris", len(df_view))
                    with col2:
                        st.metric("Total Kolom", len(df_view.columns))
                    with col3:
                        if 'prediksi_anomali' in df_view.columns:
                            anomaly_count = df_view['prediksi_anomali'].sum()
                            st.metric("Anomali", anomaly_count)

                    with st.expander("📊 Data Lengkap", expanded=True):
                        st.dataframe(df_view)
                else:
                    st.warning(f"⚠️ Data dengan ID {selected_id} tidak ditemukan")
            except Exception as e:
                logger.error(f"View data error: {str(e)}")
                st.error(f"❌ Gagal menampilkan data: {str(e)}")

        st.markdown("---")
        st.subheader("📈 Monitoring Performa")

        if st.button("📊 Analisis Performa Historis"):
            render_performance_analysis()

    except Exception as e:
        logger.error(f"History page error: {str(e)}")
        st.error(f"❌ Gagal memuat riwayat: {str(e)}")


# ===== ABOUT PAGE =====
def handle_about_page():
    """Handle about page"""
    st.markdown('<div class="main-title">ℹ️ Tentang Aplikasi</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-text">Sistem Deteksi Anomali Transaksi v3.0</div>', unsafe_allow_html=True)

    st.markdown("""
    ### 🎯 Versi 3.0 - Full Featured Edition

    **New Features:**
    - 🎲 **Data Generator**: Generate unlimited synthetic data
    - 📄 **Invoice Parser**: AI-powered OCR batch processing
    - 🔗 **Auto-Match**: Automated invoice-REKAP matching

    **Existing Features:**
    - 📦 Flexible column mapping
    - 🔍 Deep learning anomaly detection
    - 🧠 Advanced model training dengan SMOTE
    - 📊 Comprehensive analytics & reporting
    """)


# ===== EXPORT ALL =====
__all__ = [
    'handle_data_generator_page',
    'handle_invoice_transaction_workflow_page',
    'handle_parser_page_flexible',
    'handle_detection_page_flexible',
    'handle_training_page_flexible',
    'handle_history_page',
    'handle_about_page'
]