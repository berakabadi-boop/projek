import cv2
import numpy as np
import pandas as pd
import re
from typing import List, Dict, Tuple, Optional
from PIL import Image
import io
import logging
import platform
import os
from difflib import get_close_matches

logger = logging.getLogger(__name__)

try:
    import pytesseract
    from pdf2image import convert_from_bytes
    OCR_AVAILABLE = True
except ImportError:
    OCR_AVAILABLE = False


class InvoiceParser:
    def __init__(self):
        self.supported_formats = ['pdf', 'png', 'jpg', 'jpeg']
        self._configure_tesseract()

        self.known_units = ['Btg', 'Lbr', 'Bkg', 'Kg', 'Klg', 'Pcs']
        self.unit_variations = {
            'Btg': ['Btg', 'Big', 'Blg', 'Bty', 'Btq', 'Biq', 'Btc'],
            'Lbr': ['Lbr', 'Lor', 'Lpr', 'Ler', 'Lhr', 'Lb'],
            'Bkg': ['Bkg', 'Bky', 'Bkq', 'Pkg', 'Bkp'],
            'Kg': ['Kg', 'Ky', 'Kq', 'Kp', 'Ko'],
            'Klg': ['Klg', 'Kly', 'Klq', 'Kiq', 'Klp'],
            'Pcs': ['Pcs', 'Pes', 'Pos', 'Pss', 'Pec', 'Pc']
        }

        self.unit_mapping = {}
        for correct, variations in self.unit_variations.items():
            for var in variations:
                self.unit_mapping[var.lower()] = correct

    def _configure_tesseract(self):
        if platform.system() == "Windows":
            possible_paths = [
                r'C:\Program Files\Tesseract-OCR\tesseract.exe',
                r'C:\Program Files (x86)\Tesseract-OCR\tesseract.exe',
                os.path.expanduser(r'~\AppData\Local\Programs\Tesseract-OCR\tesseract.exe')
            ]
            for path in possible_paths:
                if os.path.exists(path):
                    pytesseract.pytesseract.tesseract_cmd = path
                    break

    def normalize_unit(self, unit_text: str) -> str:
        unit_clean = unit_text.strip()
        unit_lower = unit_clean.lower()

        if unit_lower in self.unit_mapping:
            return self.unit_mapping[unit_lower]

        all_variations = []
        for correct, variations in self.unit_variations.items():
            all_variations.extend([(v.lower(), correct) for v in variations])

        matches = get_close_matches(unit_lower, [v[0] for v in all_variations], n=1, cutoff=0.6)
        if matches:
            for var, correct in all_variations:
                if var == matches[0]:
                    return correct

        return unit_clean

    def extract_text_from_pdf_direct(self, pdf_bytes: bytes) -> Optional[str]:
        try:
            import fitz
            doc = fitz.open(stream=pdf_bytes, filetype="pdf")
            text = ""
            for page_num in range(len(doc)):
                page = doc[page_num]
                page_text = page.get_text()
                text += page_text + "\n"
            doc.close()

            if len(text.strip()) > 50:
                logger.info(f"Extracted text directly from PDF: {len(text)} chars")
                return text
            return None
        except:
            return None

    def pdf_to_images(self, pdf_bytes: bytes) -> List[Image.Image]:
        try:
            images = convert_from_bytes(pdf_bytes, dpi=400)
            return images
        except Exception as e:
            logger.error(f"PDF conversion error: {str(e)}")
            return []

    def extract_text_from_image(self, image: Image.Image) -> str:
        if not OCR_AVAILABLE:
            raise ImportError("OCR libraries not installed")
        try:
            text = pytesseract.image_to_string(image, lang='eng')
            return text
        except:
            return ""

    def clean_ocr_text(self, text: str) -> str:
        text = text.replace('|', ' ')
        text = text.replace('\\', ' ')
        text = text.encode('ascii', 'ignore').decode('ascii')
        lines = text.split('\n')
        cleaned_lines = [re.sub(r'[ \t]+', ' ', line.strip()) for line in lines]
        return '\n'.join(cleaned_lines)

    def parse_invoice_header(self, text: str) -> Dict[str, str]:
        header = {}

        inv_match = re.search(r'(FP\d{2}-\d{2}-\d{4})', text)
        if inv_match:
            header['invoice_number'] = inv_match.group(1)

        date_match = re.search(r'Tgl\s*[:.]\s*(\d{1,2}\s+[A-Za-z]+\s+\d{4})', text, re.IGNORECASE)
        if date_match:
            header['date'] = date_match.group(1)

        cust_match = re.search(r'KIRIM\s+KE\s*[:.]\s*([^\n]+?)(?=\s+No\s+Nama|$)', text, re.IGNORECASE)
        if cust_match:
            customer = cust_match.group(1).strip()
            customer = re.sub(r'\s+(No|Nama).*', '', customer)
            header['customer'] = customer.strip()

        total_match = re.search(r'Total\s*[:.]\s*([\d,\.]+)', text, re.IGNORECASE)
        if total_match:
            try:
                total_str = total_match.group(1).replace(',', '').replace('.', '')
                header['total'] = float(total_str)
            except:
                pass

        return header

    def extract_numbers_from_text(self, text: str) -> List[float]:
        """Extract numbers - prioritize formatted numbers (with commas)"""
        numbers = []
        seen = set()

        # PRIORITY 1: Numbers with thousand separators
        pattern_comma = r'(\d{1,3}(?:,\d{3})+)'
        for match in re.finditer(pattern_comma, text):
            num_str = match.group(1)
            num = float(num_str.replace(',', ''))
            if num not in seen:
                numbers.append(num)
                seen.add(num)

        # PRIORITY 2: Numbers near units
        unit_patterns = r'\b(Btg|Lbr|Bkg|Kg|Klg|Pcs)\b'
        unit_match = re.search(unit_patterns, text, re.IGNORECASE)

        if unit_match:
            unit_pos = unit_match.start()
            text_near_unit = text[max(0, unit_pos - 10):unit_pos].strip()
            qty_pattern = r'(\d{1,2})\s*$'
            qty_match = re.search(qty_pattern, text_near_unit)

            if qty_match:
                num = float(qty_match.group(1))
                if num not in seen and 1 <= num <= 100:
                    numbers.append(num)
                    seen.add(num)

        # PRIORITY 3: Plain numbers if still not enough
        if len(numbers) < 2:
            pattern_plain = r'(?<![,\.\d])(\d+)(?![,\.\d])'
            for match in re.finditer(pattern_plain, text):
                num = float(match.group(1))
                if num not in seen and 1 <= num <= 1000:
                    numbers.append(num)
                    seen.add(num)

        return sorted(numbers)

    def reconstruct_table_items(self, lines: List[str]) -> List[str]:
        logger.info(f"reconstruct_table_items called with {len(lines)} lines")

        header_idx = -1
        for i, line in enumerate(lines):
            if 'Nama' in line and 'Barang' in line:
                header_idx = i
                logger.info(f"Found header at line {i}: {line}")
                break

        if header_idx == -1:
            logger.info("No table header found, returning original lines")
            return lines

        end_idx = len(lines)
        for i in range(header_idx, len(lines)):
            if re.search(r'(Terbilang|Total\s*:|Keterangan)', lines[i], re.IGNORECASE):
                end_idx = i
                logger.info(f"Found table end at line {i}: {lines[i]}")
                break

        table_lines = lines[header_idx + 6:end_idx]
        logger.info(f"Table content lines ({len(table_lines)}): {table_lines}")

        reconstructed = []
        buffer = []

        for line in table_lines:
            line = line.strip()
            if not line:
                continue

            buffer.append(line)
            logger.debug(f"Buffer ({len(buffer)}): {buffer}")

            if len(buffer) >= 5:
                if re.match(r'[\d,]+', buffer[-1]):
                    unit_idx = -3

                    if buffer[unit_idx] in ['Btg', 'Lbr', 'Bkg', 'Kg', 'Klg', 'Pcs']:
                        item_line = ' '.join(buffer)
                        reconstructed.append(item_line)
                        logger.info(f"Reconstructed item ({len(buffer)} elements): [{item_line}]")
                        buffer = []
                    else:
                        logger.debug(f"buffer[{unit_idx}] is not a unit: {buffer[unit_idx]}")
                        if len(buffer) >= 6:
                            logger.debug("Buffer too long without match, clearing first element")
                            buffer.pop(0)
                else:
                    logger.debug(f"buffer[-1] is not a number: {buffer[-1]}")

        if len(buffer) >= 5:
            item_line = ' '.join(buffer)
            reconstructed.append(item_line)
            logger.info(f"Reconstructed from remaining buffer ({len(buffer)} elements): [{item_line}]")

        logger.info(f"Total reconstructed: {len(reconstructed)} items")

        result = lines[:header_idx] + reconstructed + lines[end_idx:]
        logger.info(f"Final result: {len(result)} lines (original={len(lines)})")

        return result

    def parse_items_line_by_line(self, text: str) -> List[Dict]:
        items = []
        lines = text.split('\n')
        lines = self.reconstruct_table_items(lines)

        logger.info(f"Analyzing {len(lines)} lines...")

        logger.info("=== ALL LINES ===")
        for i, l in enumerate(lines):
            logger.info(f"  [{i}] {l[:80]}")
        logger.info("=================")

        for line_num, line in enumerate(lines):
            line_clean = line.strip()

            if len(line_clean) < 15:
                continue

            if re.search(
                    r'^(CV\.|FAKTUR|Gudang|No\s*[:.:]|Tgl|Jam|KIRIM|Terbilang|Keterangan|Barang|PEMBAYARAN|Harga\s+sudah|a\s*n)',
                    line_clean, re.IGNORECASE):
                continue

            unit_found = None
            for unit in self.known_units:
                if re.search(rf'\b{unit}\b', line_clean, re.IGNORECASE):
                    unit_found = unit
                    break

            if not unit_found:
                for correct, variations in self.unit_variations.items():
                    for var in variations:
                        if re.search(rf'\b{var}\b', line_clean, re.IGNORECASE):
                            unit_found = correct
                            break
                    if unit_found:
                        break

            if not unit_found:
                continue

            numbers = self.extract_numbers_from_text(line_clean)

            logger.info(f"  Line {line_num}: [{line_clean[:60]}...] Unit={unit_found}, Numbers={numbers}")

            if len(numbers) < 2:
                logger.info(f"    Skipped: not enough numbers")
                continue

            try:
                item = self._parse_item(line_clean, unit_found, numbers, line_num)
                if item:
                    items.append(item)
                    logger.info(
                        f"    OK: {item['nama_barang'][:30]} | {item['qty']} {item['unit']} @ {item['harga_satuan']:,.0f} = {item['total']:,.0f}")
                else:
                    logger.info(f"    Skipped: parser returned None")
            except Exception as e:
                logger.error(f"    Error: {e}")

        logger.info(f"[RESULT] Total items parsed: {len(items)}")
        return items

    def _parse_item(self, line: str, unit: str, numbers: List[float], line_num: int) -> Optional[Dict]:
        unit_match = re.search(rf'\b{unit}\b', line, re.IGNORECASE)
        if not unit_match:
            return None

        unit_pos = unit_match.start()
        product_name = line[:unit_pos].strip()
        product_name = re.sub(r'^\d+\s+', '', product_name).strip()

        if len(product_name) < 3:
            return None

        unit_normalized = self.normalize_unit(unit_match.group(0))
        nums = numbers

        # ===== PRIORITY 1: 3 numbers (qty, price, total) =====
        if len(nums) >= 3:
            for i in range(len(nums) - 2):
                q, p, t = nums[i], nums[i + 1], nums[i + 2]

                if not (1 <= q <= 1000):
                    continue
                if p < 100:
                    continue
                if t < p:
                    continue

                expected = q * p
                diff_pct = abs(expected - t) / max(t, 1) * 100

                # ✅ ACCEPT UP TO 50% DIFFERENCE
                if diff_pct < 50:
                    logger.info(
                        f"    Pattern 3nums: qty={q}, price={p:,.0f}, total={t:,.0f} (expected={expected:,.0f}, diff={diff_pct:.1f}%)")

                    # ✅ ALWAYS USE EXTRACTED TOTAL
                    return {
                        'nama_barang': product_name,
                        'qty': int(round(q)),
                        'unit': unit_normalized,
                        'harga_satuan': p,
                        'total': t
                    }

        # ===== PRIORITY 2: 2 numbers [qty, price] =====
        if len(nums) == 2:
            q, p = nums[0], nums[1]
            if 1 <= q <= 100 and p >= 1000:
                logger.info(f"    Pattern 2nums [q,p]: qty={q}, price={p:,.0f}")
                return {
                    'nama_barang': product_name,
                    'qty': int(round(q)),
                    'unit': unit_normalized,
                    'harga_satuan': p,
                    'total': q * p
                }

        # ===== PRIORITY 3: 2 numbers [price, total] =====
        if len(nums) >= 2:
            p, t = nums[-2], nums[-1]
            if p >= 100 and t >= p:
                q = round(t / p)
                if 1 <= q <= 1000:
                    expected = q * p
                    diff_pct = abs(expected - t) / max(t, 1) * 100
                    if diff_pct < 30:
                        logger.info(f"    Pattern 2nums [p,t]: inferred qty={q}, price={p:,.0f}, total={t:,.0f}")
                        return {
                            'nama_barang': product_name,
                            'qty': q,
                            'unit': unit_normalized,
                            'harga_satuan': p,
                            'total': t
                        }

        return None

    def validate_and_fix_items(self, items: List[Dict]) -> List[Dict]:
        
        logger.info(f"validate_and_fix_items: Processing {len(items)} items")
        fixed = []

        for idx, item in enumerate(items):
            expected = item['qty'] * item['harga_satuan']
            actual = item['total']
            diff_pct = abs(expected - actual) / max(actual, 1) * 100

            logger.info(f"  Item {idx + 1}: {item['nama_barang'][:30]}")
            logger.info(f"    Before: qty={item['qty']}, price={item['harga_satuan']:,.0f}, total={actual:,.0f}")
            logger.info(f"    Expected: {expected:,.0f}, Diff: {diff_pct:.1f}%")

            # ONLY FIX IF EXTREME (>50% = likely OCR error)
            if diff_pct > 50:
                logger.warning(f"    FIXING: Extreme diff ({diff_pct:.1f}%), using calculated total")
                item['total'] = expected
            else:
                logger.info(f"    KEEPING: Extracted total trusted (diff={diff_pct:.1f}% OK)")

            item['nama_barang'] = re.sub(r'\s+', ' ', item['nama_barang']).strip()

            logger.info(f"    After: total={item['total']:,.0f}")
            fixed.append(item)

        return fixed

    def validate_invoice_data(self, header: Dict, items: List[Dict]) -> Tuple[bool, List[str]]:
        errors = []

        if not header.get('invoice_number'):
            errors.append("Missing invoice_number")
        if not header.get('date'):
            errors.append("Missing date")
        if not items:
            errors.append("No items found")
            return False, errors

        items_total = sum(item['total'] for item in items)
        logger.info(f"validate_invoice_data: Sum of item totals = {items_total:,.0f}")

        if 'total' in header:
            stated = header['total']
            logger.info(f"  Header stated total: {stated:,.0f}")

            calc = items_total
            calc_ppn = calc * 1.1

            diff1 = abs(calc - stated) / stated * 100
            diff2 = abs(calc_ppn - stated) / stated * 100

            logger.info(f"  Items total: {calc:,.0f}")
            logger.info(f"  Items + PPN (10%): {calc_ppn:,.0f}")
            logger.info(f"  Diff without PPN: {diff1:.2f}%")
            logger.info(f"  Diff with PPN: {diff2:.2f}%")

            # ✅ RELAXED: Allow up to 5% difference
            if diff1 > 5 and diff2 > 5:
                errors.append(f"Total mismatch: Items={calc:,.0f} (+PPN={calc_ppn:,.0f}) vs Stated={stated:,.0f}")
                logger.warning(f"  Total validation FAILED")
            else:
                logger.info(f"  Total validation PASSED")

        return len(errors) == 0, errors

    def parse_invoice(self, file_bytes: bytes, filename: str) -> Dict:
        result = {
            'success': False,
            'filename': filename,
            'header': {},
            'items': [],
            'errors': []
        }

        try:
            file_ext = filename.split('.')[-1].lower()

            if file_ext not in self.supported_formats:
                result['errors'].append(f"Unsupported format: {file_ext}")
                return result

            logger.info(f"Parsing {filename}")

            if file_ext == 'pdf':
                text_direct = self.extract_text_from_pdf_direct(file_bytes)

                if text_direct and len(text_direct) > 100:
                    text = text_direct
                    logger.info("Using direct PDF extraction")
                else:
                    images = self.pdf_to_images(file_bytes)
                    if not images:
                        result['errors'].append("PDF conversion failed")
                        return result
                    text = self.extract_text_from_image(images[0])
            else:
                image = Image.open(io.BytesIO(file_bytes))
                text = self.extract_text_from_image(image)

            text = self.clean_ocr_text(text)

            if not text.strip():
                result['errors'].append("No text extracted")
                return result

            header = self.parse_invoice_header(text)
            result['header'] = header
            logger.info(f"Header parsed: {header}")

            items = self.parse_items_line_by_line(text)
            logger.info(f"Items parsed (before validation): {len(items)} items")

            # ✅ LOG BEFORE FIX
            for idx, item in enumerate(items):
                logger.info(f"  PRE-FIX Item {idx + 1}: {item['nama_barang'][:30]} | total={item['total']:,.0f}")

            if items:
                items = self.validate_and_fix_items(items)
                logger.info(f"Items after validation: {len(items)} items")

                # ✅ LOG AFTER FIX
                for idx, item in enumerate(items):
                    logger.info(f"  POST-FIX Item {idx + 1}: {item['nama_barang'][:30]} | total={item['total']:,.0f}")

            result['items'] = items
            result['raw_text'] = text

            is_valid, errors = self.validate_invoice_data(header, items)

            if errors:
                result['errors'].extend(errors)

            result['success'] = is_valid

            logger.info(f"Parse result: success={is_valid}, items={len(items)}, errors={errors}")

        except Exception as e:
            logger.error(f"Parse error: {str(e)}", exc_info=True)
            result['errors'].append(f"Parse error: {str(e)}")

        return result

    def batch_parse_invoices(self, files: List[Tuple[bytes, str]], progress_callback=None):
        all_items = []
        failed_files = []
        total_files = len(files)

        for idx, (file_bytes, filename) in enumerate(files):
            if progress_callback:
                progress_callback(idx + 1, total_files)

            result = self.parse_invoice(file_bytes, filename)

            if result['success']:
                for item in result['items']:
                    item_data = {
                        'invoice_number': result['header'].get('invoice_number', ''),
                        'date': result['header'].get('date', ''),
                        'customer': result['header'].get('customer', ''),
                        'nama_barang': item['nama_barang'],
                        'qty': item['qty'],
                        'unit': item['unit'],
                        'harga_satuan': item['harga_satuan'],
                        'total': item['total'],
                        'source_file': filename
                    }
                    all_items.append(item_data)
            else:
                failed_files.append({
                    'filename': filename,
                    'errors': result['errors']
                })

        df = pd.DataFrame(all_items)
        return df, failed_files

    def format_for_ml(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Format matched data for ML

        ✅ FIXED: Handle duplicate columns properly
        """
        df_ml = df.copy()

        # ✅ FIX 1: Remove duplicate columns IMMEDIATELY
        # This is crucial - must be done BEFORE any operations
        df_ml = df_ml.loc[:, ~df_ml.columns.duplicated(keep='first')]

        logger.info(f"Columns after deduplication: {df_ml.columns.tolist()}")

        # ✅ FIX 2: Rename columns carefully (check if exists first)
        # Priority: use invoice columns for item details, REKAP columns for transaction info

        # Handle nomor_faktur
        if 'invoice_number' in df_ml.columns and 'nomor_faktur' not in df_ml.columns:
            df_ml['nomor_faktur'] = df_ml['invoice_number']
        elif 'invoice_number' in df_ml.columns and 'nomor_faktur' in df_ml.columns:
            # Drop invoice_number if nomor_faktur exists
            df_ml = df_ml.drop(columns=['invoice_number'])

        # Handle tanggal/date
        if 'date' in df_ml.columns:
            if 'tanggal' not in df_ml.columns:
                df_ml['tanggal'] = df_ml['date']
            df_ml = df_ml.drop(columns=['date'], errors='ignore')

        # Handle qty/jumlah
        if 'qty' in df_ml.columns:
            if 'jumlah' not in df_ml.columns:
                df_ml['jumlah'] = df_ml['qty']
            df_ml = df_ml.drop(columns=['qty'], errors='ignore')

        # Handle total/total_barang
        if 'total' in df_ml.columns:
            if 'total_barang' not in df_ml.columns:
                df_ml['total_barang'] = df_ml['total']
            df_ml = df_ml.drop(columns=['total'], errors='ignore')

        # Format nama_barang (add quantity suffix)
        if 'nama_barang' in df_ml.columns and 'jumlah' in df_ml.columns:
            df_ml['nama_barang'] = df_ml['nama_barang'].astype(str) + ' ' + df_ml['jumlah'].astype(str) + 'x'

        # ✅ FIX 3: Calculate total_transaksi using nomor_faktur_norm (guaranteed unique)
        if 'nomor_faktur_norm' in df_ml.columns and 'total_barang' in df_ml.columns:
            # Group by normalized invoice number
            total_per_invoice = df_ml.groupby('nomor_faktur_norm', as_index=False)['total_barang'].sum()
            total_per_invoice.columns = ['nomor_faktur_norm', 'total_transaksi']

            # Merge back
            df_ml = df_ml.drop(columns=['total_transaksi'], errors='ignore')  # Remove if exists
            df_ml = df_ml.merge(total_per_invoice, on='nomor_faktur_norm', how='left')

        # Handle customer columns
        if 'customer_invoice' in df_ml.columns and 'customer_rekap' in df_ml.columns:
            # Prefer REKAP customer (more reliable)
            df_ml['customer'] = df_ml['customer_rekap'].fillna(df_ml['customer_invoice'])
            df_ml = df_ml.drop(columns=['customer_invoice', 'customer_rekap'], errors='ignore')
        elif 'customer_invoice' in df_ml.columns:
            df_ml['customer'] = df_ml['customer_invoice']
            df_ml = df_ml.drop(columns=['customer_invoice'], errors='ignore')
        elif 'customer_rekap' in df_ml.columns:
            df_ml['customer'] = df_ml['customer_rekap']
            df_ml = df_ml.drop(columns=['customer_rekap'], errors='ignore')

        # ✅ FIX 4: Select final columns (only those that exist)
        output_columns = [
            'nomor_faktur', 'tanggal', 'nama_barang',
            'jumlah', 'harga_satuan', 'total_barang', 'total_transaksi',
            'customer', 'payment_method', 'source_file',
            'validation_status', 'total_diff_pct'
        ]

        # Keep only existing columns
        output_columns = [col for col in output_columns if col in df_ml.columns]

        # ✅ FIX 5: Final check for duplicates
        result_df = df_ml[output_columns]
        result_df = result_df.loc[:, ~result_df.columns.duplicated(keep='first')]

        logger.info(f"Final output columns: {result_df.columns.tolist()}")

        return result_df


def parse_invoice_file(file_bytes: bytes, filename: str) -> Dict:
    parser = InvoiceParser()
    return parser.parse_invoice(file_bytes, filename)


def batch_parse_invoice_files(files: List[Tuple[bytes, str]]):
    parser = InvoiceParser()
    return parser.batch_parse_invoices(files)