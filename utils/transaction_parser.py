# utils/transaction_parser.py 


import re
import pandas as pd
import numpy as np
from typing import List, Dict, Tuple, Optional
import logging

logger = logging.getLogger(__name__)

try:
    import pytesseract
    from pdf2image import convert_from_bytes
    from PIL import Image
    import cv2
    import io

    OCR_AVAILABLE = True
except ImportError:
    OCR_AVAILABLE = False
    logger.warning("OCR libraries not available")


class TransactionTableParser:
    """Parser untuk REKAP PENJUALAN table format"""

    def __init__(self):
        # Pattern untuk detect customer group
        self.customer_pattern = r'^-[A-Z]-\s+(.+)$'

        # Main transaction pattern - flexible with optional '='
        self.transaction_pattern = r'(FP\d{2}-\d{2}-\d{4})\s+(.*?)\s+(\d{1,2}\s+[A-Za-z]+\s+\d{4})'

        # Pattern untuk header detection
        self.header_pattern = r'SINAR BAJA MANDIRI STEEL'
        self.date_range_pattern = r'Dari\s+(\d{1,2}\s+[A-Za-z]+\s+\d{4})\s+ke\s+(\d{1,2}\s+[A-Za-z]+\s+\d{4})'

    def parse_amount(self, amount_str: str) -> float:
        """Robust amount parsing - handles decimals and thousands"""
        if not amount_str:
            return 0.0

        amount_str = amount_str.strip()

        # Remove '=' if present
        amount_str = amount_str.replace('=', '')

        # Count separators
        comma_count = amount_str.count(',')
        dot_count = amount_str.count('.')

        # No separators
        if comma_count == 0 and dot_count == 0:
            try:
                return float(amount_str)
            except:
                return 0.0

        # With dots
        if '.' in amount_str:
            parts = amount_str.split('.')
            last_part_len = len(parts[-1])

            # Decimal separator: 1-2 digits after dot
            if last_part_len <= 2 and last_part_len > 0:
                return float(amount_str.replace(',', ''))
            else:
                # Thousand separator
                return float(amount_str.replace('.', ''))

        # With commas
        if ',' in amount_str:
            parts = amount_str.split(',')
            last_part_len = len(parts[-1])

            # Decimal separator
            if last_part_len <= 2 and last_part_len > 0:
                test_value = float(amount_str.replace(',', '.'))
                if test_value < 1000:
                    return test_value
            # Thousand separator
            return float(amount_str.replace(',', ''))

        # Mixed
        if '.' in amount_str and ',' in amount_str:
            return float(amount_str.replace(',', ''))

        # Fallback
        try:
            return float(amount_str.replace(',', '').replace('.', ''))
        except Exception as e:
            logger.debug(f"Failed to parse amount '{amount_str}': {e}")
            return 0.0

    def parse_transaction_line(self, line: str, current_customer: str) -> Optional[Dict]:
        
        line = line.strip()

        # Try to match invoice number, keterangan, and date
        match = re.search(self.transaction_pattern, line)

        if match:
            invoice_no = match.group(1)
            keterangan = match.group(2).strip()
            tanggal = match.group(3)

            # Extract everything after the date
            remaining_text = line[match.end(3):].strip()

            # Find all numbers in remaining text (handles =3076000 or = 3076000 or just 3076000)
            # This regex finds numbers with optional comma/dot separators
            number_pattern = r'=?\s*([\d,\.]+)'
            numbers_found = re.findall(number_pattern, remaining_text)

            # Clean up the numbers (remove empty strings)
            numbers = [n.strip() for n in numbers_found if n.strip()]

            if len(numbers) >= 2:
                # Take the last 2 numbers as jumlah and nilai_faktur
                jumlah_str = numbers[-2]
                nilai_faktur_str = numbers[-1]

                try:
                    jumlah = self.parse_amount(jumlah_str)
                    nilai_faktur = self.parse_amount(nilai_faktur_str)

                    # Basic sanity check
                    if jumlah <= 0 or nilai_faktur <= 0:
                        logger.debug(f"Invalid amounts: jumlah={jumlah}, nilai_faktur={nilai_faktur}")
                        return None

                    return {
                        'nomor_faktur': invoice_no,
                        'customer': current_customer,
                        'keterangan': keterangan if keterangan else '',
                        'tanggal': tanggal,
                        'jumlah': jumlah,
                        'nilai_faktur': nilai_faktur
                    }
                except ValueError as e:
                    logger.debug(f"Amount parsing error: {e}")
                    return None

        # Alternative simpler pattern (no keterangan)
        alt_pattern = r'(FP\d{2}-\d{2}-\d{4})\s+(\d{1,2}\s+[A-Za-z]+\s+\d{4})\s*(.+)'
        alt_match = re.search(alt_pattern, line)

        if alt_match:
            invoice_no = alt_match.group(1)
            tanggal = alt_match.group(2)
            remaining = alt_match.group(3)

            # Extract numbers from remaining part
            number_pattern = r'=?\s*([\d,\.]+)'
            numbers_found = re.findall(number_pattern, remaining)
            numbers = [n.strip() for n in numbers_found if n.strip()]

            if len(numbers) >= 2:
                try:
                    jumlah = self.parse_amount(numbers[-2])
                    nilai_faktur = self.parse_amount(numbers[-1])

                    if jumlah > 0 and nilai_faktur > 0:
                        return {
                            'nomor_faktur': invoice_no,
                            'customer': current_customer,
                            'keterangan': '',
                            'tanggal': tanggal,
                            'jumlah': jumlah,
                            'nilai_faktur': nilai_faktur
                        }
                except ValueError:
                    pass

        return None

    def preprocess_image(self, image: np.ndarray) -> np.ndarray:
        """Preprocess image for OCR"""
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image

        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        enhanced = clahe.apply(gray)
        denoised = cv2.fastNlMeansDenoising(enhanced, h=10)
        binary = cv2.adaptiveThreshold(
            denoised, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY, 11, 2
        )
        return binary

    def pdf_to_images(self, pdf_bytes: bytes) -> List[Image.Image]:
        """Convert PDF to images"""
        try:
            images = convert_from_bytes(pdf_bytes, dpi=300)
            return images
        except Exception as e:
            logger.error(f"PDF conversion error: {str(e)}")
            return []

    def extract_text_from_image(self, image: Image.Image) -> str:
        """Extract text using OCR"""
        if not OCR_AVAILABLE:
            raise ImportError("OCR libraries not installed")

        img_cv = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
        processed = self.preprocess_image(img_cv)
        custom_config = r'--oem 3 --psm 6 -l eng'
        text = pytesseract.image_to_string(processed, config=custom_config)
        return text

    def parse_header_info(self, text: str) -> Dict[str, str]:
        """Extract header information"""
        info = {}
        date_match = re.search(self.date_range_pattern, text)
        if date_match:
            info['date_from'] = date_match.group(1)
            info['date_to'] = date_match.group(2)
        return info

    def extract_customer_name(self, line: str) -> Optional[str]:
        """Extract customer name from group header"""
        match = re.search(self.customer_pattern, line.strip())
        if match:
            return match.group(1).strip()
        return None

    def clean_payment_method(self, keterangan: str) -> str:
        """Extract clean payment method"""
        if not keterangan:
            return 'UNKNOWN'

        keterangan = keterangan.upper().strip()

        if 'CASH' in keterangan or 'KAS' in keterangan:
            return 'CASH'
        elif 'TRF' in keterangan or 'TRANSFER' in keterangan:
            return 'TRANSFER'
        elif 'DEBIT' in keterangan:
            return 'DEBIT'
        elif 'BAYAR' in keterangan or 'TEMPO' in keterangan:
            return 'TEMPO'
        elif 'KARGO' in keterangan or 'REGULER' in keterangan or 'INSTAN' in keterangan:
            return 'DELIVERY'
        else:
            return keterangan if len(keterangan) < 20 else 'OTHER'

    def parse_table_text(self, text: str, debug_mode: bool = False) -> List[Dict]:
       
        transactions = []
        lines = text.split('\n')
        current_customer = 'UNKNOWN'

        failed_lines = []

        for line_num, line in enumerate(lines):
            if not line.strip():
                continue

            # Check for customer group header
            customer = self.extract_customer_name(line)
            if customer:
                current_customer = customer
                if debug_mode:
                    logger.info(f"Line {line_num}: Customer group = {customer}")
                continue

            # Check if line contains invoice pattern
            if re.search(r'FP\d{2}-\d{2}-\d{4}', line):
                transaction = self.parse_transaction_line(line, current_customer)

                if transaction:
                    transactions.append(transaction)
                    if debug_mode:
                        logger.info(f"Line {line_num}: [OK] Parsed {transaction['nomor_faktur']}")
                else:
                    failed_lines.append({
                        'line_num': line_num,
                        'line': line,
                        'customer': current_customer
                    })
                    if debug_mode:
                        logger.warning(f"Line {line_num}: [FAIL] Could not parse: {line[:80]}")

        # Log summary
        if debug_mode:
            logger.info(f"Parse summary: {len(transactions)} success, {len(failed_lines)} failed")

            if failed_lines:
                logger.warning("Failed lines detail:")
                for failed in failed_lines:
                    logger.warning(f"  Line {failed['line_num']}: {failed['line'][:100]}")

        return transactions

    def validate_transactions(self, df: pd.DataFrame) -> Tuple[bool, List[str]]:
       
        errors = []
        warnings = []

        required_cols = ['nomor_faktur', 'customer', 'tanggal', 'jumlah', 'nilai_faktur']
        missing_cols = [col for col in required_cols if col not in df.columns]

        if missing_cols:
            errors.append(f"Missing required columns: {missing_cols}")
            return False, errors

        if df.empty:
            errors.append("No transactions found in file")
            return False, errors

        # Check for invalid amounts (zero or negative)
        invalid_amounts = df[(df['jumlah'] <= 0) | (df['nilai_faktur'] <= 0)]
        if not invalid_amounts.empty:
            errors.append(f"{len(invalid_amounts)} transaction(s) with invalid amounts (zero or negative)")
            if len(invalid_amounts) <= 5:
                # Show details for small number of errors
                for idx, row in invalid_amounts.iterrows():
                    errors.append(
                        f"  - {row['nomor_faktur']}: jumlah={row['jumlah']}, nilai_faktur={row['nilai_faktur']}")

        # Check for duplicates (warning only, not critical error)
        duplicates = df[df.duplicated(subset=['nomor_faktur'], keep=False)]
        if not duplicates.empty:
            warning_msg = f"{len(duplicates)} duplicate invoice number(s) found"
            warnings.append(warning_msg)
            logger.warning(warning_msg)

            # Show which invoices are duplicated
            dup_invoices = duplicates['nomor_faktur'].unique()
            if len(dup_invoices) <= 10:
                logger.warning(f"Duplicate invoices: {', '.join(dup_invoices)}")

        # Return success if no critical errors (warnings are OK)
        return len(errors) == 0, errors

    def parse_rekap_file(self, file_bytes: bytes, filename: str, debug_mode: bool = False) -> Dict:
        
        result = {
            'success': False,
            'filename': filename,
            'data': pd.DataFrame(),
            'errors': [],
            'summary': {}
        }

        try:
            file_ext = filename.split('.')[-1].lower()

            if file_ext not in ['pdf', 'png', 'jpg', 'jpeg']:
                result['errors'].append(f"Unsupported format: {file_ext}")
                return result

            # Convert to images
            if file_ext == 'pdf':
                images = self.pdf_to_images(file_bytes)
                if not images:
                    result['errors'].append("Failed to convert PDF to images")
                    return result
            else:
                images = [Image.open(io.BytesIO(file_bytes))]

            # Extract text from all pages
            all_transactions = []

            for page_num, image in enumerate(images):
                try:
                    text = self.extract_text_from_image(image)
                    transactions = self.parse_table_text(text, debug_mode=debug_mode)
                    all_transactions.extend(transactions)

                except Exception as e:
                    logger.error(f"Error parsing page {page_num + 1}: {str(e)}")
                    result['errors'].append(f"Page {page_num + 1} error: {str(e)}")

            # Create DataFrame
            if all_transactions:
                df = pd.DataFrame(all_transactions)

                # Clean payment method
                df['payment_method'] = df['keterangan'].apply(self.clean_payment_method)

                # Validate
                is_valid, validation_errors = self.validate_transactions(df)

                if validation_errors:
                    result['errors'].extend(validation_errors)

                # Summary statistics
                result['summary'] = {
                    'total_transactions': len(df),
                    'unique_customers': df['customer'].nunique(),
                    'unique_invoices': df['nomor_faktur'].nunique(),
                    'total_amount': df['nilai_faktur'].sum(),
                    'date_range': f"{df['tanggal'].iloc[0]} - {df['tanggal'].iloc[-1]}" if len(df) > 0 else "N/A",
                    'payment_methods': df['payment_method'].value_counts().to_dict()
                }

                result['data'] = df
                result['success'] = is_valid
            else:
                result['errors'].append("No transactions could be extracted from file")

        except Exception as e:
            logger.error(f"REKAP parsing error: {str(e)}")
            result['errors'].append(f"Parsing error: {str(e)}")

        return result

    def format_for_matching(self, df: pd.DataFrame) -> pd.DataFrame:
        """Format for matching with invoices"""
        df_formatted = df.copy()
        df_formatted['nomor_faktur_normalized'] = df_formatted['nomor_faktur'].str.strip().str.upper()

        output_cols = [
            'nomor_faktur', 'nomor_faktur_normalized', 'customer',
            'payment_method', 'keterangan', 'tanggal', 'jumlah', 'nilai_faktur'
        ]
        output_cols = [col for col in output_cols if col in df_formatted.columns]

        return df_formatted[output_cols]


# Helper functions
def parse_rekap_transaction(file_bytes: bytes, filename: str, debug_mode: bool = False) -> Dict:
    """Quick parse helper with debug mode support"""
    parser = TransactionTableParser()
    return parser.parse_rekap_file(file_bytes, filename, debug_mode=debug_mode)


def match_invoice_with_rekap(
        invoice_df: pd.DataFrame,
        rekap_df: pd.DataFrame
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
   
    invoice_df = invoice_df.copy()
    rekap_df = rekap_df.copy()

    # Normalize invoice numbers for matching
    invoice_df['nomor_faktur_norm'] = invoice_df['invoice_number'].str.strip().str.upper()
    rekap_df['nomor_faktur_norm'] = rekap_df['nomor_faktur'].str.strip().str.upper()

    # Calculate total per invoice from items
    invoice_totals = invoice_df.groupby('nomor_faktur_norm')['total'].sum().reset_index()
    invoice_totals.columns = ['nomor_faktur_norm', 'invoice_total_calculated']

    invoice_df = invoice_df.merge(invoice_totals, on='nomor_faktur_norm', how='left')

    # Match by invoice number
    matched = invoice_df.merge(
        rekap_df,
        left_on='nomor_faktur_norm',
        right_on='nomor_faktur_norm',
        how='inner',
        suffixes=('_invoice', '_rekap')
    )

    # Add validation info (for reference only, not blocking)
    if not matched.empty and 'invoice_total_calculated' in matched.columns and 'nilai_faktur' in matched.columns:
        invoice_total = matched['invoice_total_calculated'].astype(float)
        rekap_total = matched['nilai_faktur'].astype(float)

        # Try both with and without PPN
        invoice_with_ppn = invoice_total * 1.1

        diff_direct = np.abs(invoice_total - rekap_total)
        diff_with_ppn = np.abs(invoice_with_ppn - rekap_total)

        diff_pct_direct = (diff_direct / rekap_total * 100)
        diff_pct_with_ppn = (diff_with_ppn / rekap_total * 100)

        # Choose the better match
        use_ppn = diff_pct_with_ppn < diff_pct_direct

        # Add validation flags (informational, not blocking)
        matched['total_match'] = np.where(
            use_ppn,
            diff_pct_with_ppn < 2.0,
            diff_pct_direct < 2.0
        )

        matched['total_diff'] = np.where(use_ppn, invoice_with_ppn - rekap_total, invoice_total - rekap_total)
        matched['total_diff_pct'] = np.where(use_ppn, diff_pct_with_ppn, diff_pct_direct).round(2)
        matched['ppn_applied'] = use_ppn
        matched['validation_status'] = np.where(matched['total_match'], 'OK', 'MISMATCH')

        logger.info(
            f"Matching complete: {len(matched['nomor_faktur_norm'].unique())} invoices matched, "
            f"{matched['total_match'].sum()} with matching totals"
        )
    else:
        # No validation possible
        matched['total_match'] = True
        matched['total_diff'] = 0
        matched['total_diff_pct'] = 0
        matched['ppn_applied'] = False
        matched['validation_status'] = 'NO_VALIDATION'

    # Find unmatched records
    matched_invoices = set(matched['nomor_faktur_norm'].unique())
    all_invoice_nums = set(invoice_df['nomor_faktur_norm'].unique())
    all_rekap_nums = set(rekap_df['nomor_faktur_norm'].unique())

    invoice_only_nums = all_invoice_nums - matched_invoices
    rekap_only_nums = all_rekap_nums - matched_invoices

    invoice_only = invoice_df[invoice_df['nomor_faktur_norm'].isin(invoice_only_nums)]
    rekap_only = rekap_df[rekap_df['nomor_faktur_norm'].isin(rekap_only_nums)]

    return matched, invoice_only, rekap_only
