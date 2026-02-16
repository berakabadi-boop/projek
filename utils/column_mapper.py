# utils/column_mapper.py


import pandas as pd
import streamlit as st
from typing import Dict, List, Optional, Tuple
from difflib import get_close_matches
import re


class ColumnMapper:
    

    # Standard column mappings with alternatives
    COLUMN_ALIASES = {
        'nama_barang': [
            'nama_barang', 'nama barang', 'namabarang',
            'nama', 'barang', 'produk', 'item', 'product',
            'name', 'item_name', 'product_name',
            'description', 'deskripsi'
        ],
        'total_transaksi': [
            'total_transaksi', 'total transaksi', 'totaltransaksi',
            'total', 'harga', 'nominal', 'amount', 'price',
            'jumlah_bayar', 'jumlah bayar', 'total_harga',
            'total_price', 'total_amount', 'nilai'
        ],
        'harga_satuan': [
            'harga_satuan', 'harga satuan', 'hargasatuan',
            'harga', 'price', 'unit_price', 'satuan',
            'harga_per_unit', 'price_per_unit'
        ],
        'tanggal': [
            'tanggal', 'tgl', 'date', 'waktu', 'time',
            'datetime', 'timestamp', 'tgl_transaksi',
            'tanggal_transaksi', 'transaction_date'
        ],
        'jumlah': [
            'jumlah', 'qty', 'quantity', 'kuantitas',
            'jml', 'amount', 'count', 'number'
        ],
        'label_anomali': [
            'label_anomali', 'label anomali', 'labelanomali',
            'label', 'anomaly', 'is_anomaly', 'anomali',
            'flag', 'status'
        ]
    }

    @staticmethod
    def normalize_column_name(col_name: str) -> str:
        
        # Convert to lowercase
        normalized = col_name.lower().strip()

        # Remove extra spaces
        normalized = re.sub(r'\s+', ' ', normalized)

        # Replace spaces with underscore
        normalized = normalized.replace(' ', '_')

        # Remove special characters except underscore
        normalized = re.sub(r'[^a-z0-9_]', '', normalized)

        return normalized

    @staticmethod
    def find_best_match(
            target_col: str,
            available_cols: List[str],
            threshold: float = 0.6
    ) -> Optional[str]:
        
        # Normalize all columns
        normalized_available = {
            ColumnMapper.normalize_column_name(col): col
            for col in available_cols
        }

        normalized_target = ColumnMapper.normalize_column_name(target_col)

        # Exact match first
        if normalized_target in normalized_available:
            return normalized_available[normalized_target]

        # Check aliases
        if target_col in ColumnMapper.COLUMN_ALIASES:
            for alias in ColumnMapper.COLUMN_ALIASES[target_col]:
                normalized_alias = ColumnMapper.normalize_column_name(alias)
                if normalized_alias in normalized_available:
                    return normalized_available[normalized_alias]

        # Fuzzy matching
        matches = get_close_matches(
            normalized_target,
            list(normalized_available.keys()),
            n=1,
            cutoff=threshold
        )

        if matches:
            return normalized_available[matches[0]]

        return None

    @staticmethod
    def auto_detect_columns(
            df: pd.DataFrame,
            required_cols: List[str],
            optional_cols: List[str] = []
    ) -> Tuple[Dict[str, str], List[str], List[str]]:
       
        mapping = {}
        found_required = []
        missing_required = []

        available_cols = list(df.columns)
        used_cols = set()

        # Try to map required columns
        for req_col in required_cols:
            match = ColumnMapper.find_best_match(req_col, available_cols)

            if match and match not in used_cols:
                mapping[req_col] = match
                found_required.append(req_col)
                used_cols.add(match)
            else:
                missing_required.append(req_col)

        # Try to map optional columns
        for opt_col in optional_cols:
            match = ColumnMapper.find_best_match(opt_col, available_cols)

            if match and match not in used_cols:
                mapping[opt_col] = match
                used_cols.add(match)

        return mapping, found_required, missing_required

    @staticmethod
    def render_mapping_interface(
            df: pd.DataFrame,
            required_cols: List[str],
            optional_cols: List[str] = [],
            file_label: str = "File"
    ) -> Optional[Dict[str, str]]:
       
        st.markdown(f"### 🔄 Mapping Kolom untuk {file_label}")

        # Auto-detect first
        auto_mapping, found, missing = ColumnMapper.auto_detect_columns(
            df, required_cols, optional_cols
        )

        # Show detection results
        if found:
            st.success(f"✅ Terdeteksi otomatis: {', '.join(found)}")

        if missing:
            st.warning(f"⚠️ Perlu mapping manual: {', '.join(missing)}")

        st.markdown("---")

        # Create mapping interface
        available_cols = ["-- Pilih Kolom --"] + list(df.columns)
        mapping = {}

        col1, col2 = st.columns([1, 2])

        with col1:
            st.markdown("**Kolom Target**")
        with col2:
            st.markdown("**Kolom di File Anda**")

        # Required columns
        st.markdown("#### Kolom Wajib:")
        for req_col in required_cols:
            col1, col2, col3 = st.columns([1, 2, 1])

            with col1:
                st.markdown(f"**{req_col}** 🔴")

            with col2:
                # Get default value from auto-detection
                default_idx = 0
                if req_col in auto_mapping:
                    default_col = auto_mapping[req_col]
                    if default_col in available_cols:
                        default_idx = available_cols.index(default_col)

                selected = st.selectbox(
                    f"map_{req_col}",
                    available_cols,
                    index=default_idx,
                    key=f"req_{req_col}",
                    label_visibility="collapsed"
                )

                if selected != "-- Pilih Kolom --":
                    mapping[req_col] = selected

            with col3:
                if req_col in auto_mapping:
                    st.markdown("✅ Auto")
                else:
                    st.markdown("❌")

        # Optional columns
        if optional_cols:
            st.markdown("#### Kolom Opsional:")
            for opt_col in optional_cols:
                col1, col2, col3 = st.columns([1, 2, 1])

                with col1:
                    st.markdown(f"**{opt_col}** 🔵")

                with col2:
                    default_idx = 0
                    if opt_col in auto_mapping:
                        default_col = auto_mapping[opt_col]
                        if default_col in available_cols:
                            default_idx = available_cols.index(default_col)

                    selected = st.selectbox(
                        f"map_{opt_col}",
                        available_cols,
                        index=default_idx,
                        key=f"opt_{opt_col}",
                        label_visibility="collapsed"
                    )

                    if selected != "-- Pilih Kolom --":
                        mapping[opt_col] = selected

                with col3:
                    if opt_col in auto_mapping:
                        st.markdown("✅ Auto")

        # Validate required columns
        missing_required = [col for col in required_cols if col not in mapping]

        if missing_required:
            st.error(f"❌ Kolom wajib belum dipilih: {', '.join(missing_required)}")
            return None

        # Check for duplicate mappings
        used_cols = list(mapping.values())
        duplicates = [col for col in used_cols if used_cols.count(col) > 1]

        if duplicates:
            st.error(f"❌ Kolom digunakan lebih dari sekali: {', '.join(set(duplicates))}")
            return None

        st.success(f"✅ Mapping valid! {len(mapping)} kolom berhasil dipetakan")

        return mapping

    @staticmethod
    def apply_mapping(
            df: pd.DataFrame,
            mapping: Dict[str, str]
    ) -> pd.DataFrame:
        """
        Apply column mapping to DataFrame

        Args:
            df: Input DataFrame
            mapping: Dictionary mapping target_col -> source_col

        Returns:
            DataFrame with renamed columns
        """
        # Create reverse mapping (source -> target)
        reverse_mapping = {v: k for k, v in mapping.items()}

        # Rename columns
        df_mapped = df.rename(columns=reverse_mapping)

        # Keep only mapped columns plus any additional columns
        mapped_cols = list(mapping.keys())

        # Get columns that exist in df_mapped
        existing_cols = [col for col in mapped_cols if col in df_mapped.columns]

        # Add unmapped original columns (might be useful)
        unmapped_cols = [col for col in df_mapped.columns if col not in existing_cols]

        return df_mapped[existing_cols + unmapped_cols]

    @staticmethod
    def validate_data_types(
            df: pd.DataFrame,
            numeric_cols: List[str] = [],
            date_cols: List[str] = []
    ) -> Tuple[bool, List[str]]:
        """
        Validate data types of mapped columns

        Args:
            df: DataFrame to validate
            numeric_cols: Columns that should be numeric
            date_cols: Columns that should be dates

        Returns:
            Tuple of (is_valid, error_messages)
        """
        errors = []

        # Check numeric columns
        for col in numeric_cols:
            if col in df.columns:
                try:
                    pd.to_numeric(df[col], errors='coerce')
                except:
                    errors.append(f"Kolom '{col}' tidak dapat dikonversi ke angka")

        # Check date columns
        for col in date_cols:
            if col in df.columns:
                try:
                    pd.to_datetime(df[col], errors='coerce')
                except:
                    errors.append(f"Kolom '{col}' tidak dapat dikonversi ke tanggal")

        return len(errors) == 0, errors

    @staticmethod
    def show_mapping_summary(mapping: Dict[str, str]):
        """
        Display mapping summary in a nice format
        """
        st.markdown("#### 📋 Ringkasan Mapping:")

        summary_df = pd.DataFrame([
            {"Kolom Target": k, "Kolom di File": v, "Status": "✅"}
            for k, v in mapping.items()
        ])

        st.dataframe(summary_df, use_container_width=True, hide_index=True)


# Helper function for quick mapping
def quick_map_columns(
        df: pd.DataFrame,
        required: List[str],
        optional: List[str] = [],
        file_label: str = "File"
) -> Optional[pd.DataFrame]:
    """
    Quick wrapper for column mapping with UI

    Returns mapped DataFrame or None if invalid
    """
    mapping = ColumnMapper.render_mapping_interface(
        df, required, optional, file_label
    )

    if mapping:
        # Show summary
        with st.expander("📋 Lihat Mapping"):
            ColumnMapper.show_mapping_summary(mapping)

        # Apply mapping
        df_mapped = ColumnMapper.apply_mapping(df, mapping)

        # Validate data types
        numeric_cols = ['total_transaksi', 'harga_satuan', 'jumlah']
        numeric_to_validate = [col for col in numeric_cols if col in mapping.keys()]

        date_cols = ['tanggal']
        date_to_validate = [col for col in date_cols if col in mapping.keys()]

        is_valid, errors = ColumnMapper.validate_data_types(
            df_mapped, numeric_to_validate, date_to_validate
        )

        if not is_valid:
            st.error("❌ Validasi tipe data gagal:")
            for error in errors:
                st.error(f"  - {error}")
            return None

        return df_mapped

    return None