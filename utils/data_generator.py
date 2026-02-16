# utils/data_generator.py

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import random
import string
from typing import List, Dict, Tuple
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import mm
from reportlab.pdfgen import canvas
from reportlab.lib import colors
from reportlab.platypus import Table, TableStyle
import io
import zipfile


class DataGenerator:
    
    def __init__(self, seed: int = None):
        if seed:
            random.seed(seed)
            np.random.seed(seed)

        # Product catalog
        self.products = {
            'HOLLOW 50/100 x 1.7 mm - 6 M': {'base_price': 255000, 'unit': 'Bkg'},
            'Plat Bordes ASLI 2 mm FULL x 4" x 8"': {'base_price': 710000, 'unit': 'Lbr'},
            'Besi UNP 200 x 6M': {'base_price': 1250000, 'unit': 'Btg'},
            'CNP 75 x 6M': {'base_price': 85000, 'unit': 'Btg'},
            'Siku 50x50x6': {'base_price': 95000, 'unit': 'Btg'},
            'Wiremesh M8 150x150': {'base_price': 250000, 'unit': 'Lbr'},
            'Besi Beton 10mm': {'base_price': 15000, 'unit': 'Btg'},
            'Seng Gelombang 0.3mm': {'base_price': 85000, 'unit': 'Lbr'},
            'Cat Besi Avian': {'base_price': 150000, 'unit': 'Klg'},
            'Paku 5cm': {'base_price': 25000, 'unit': 'Kg'},
            'Mur Baut M12': {'base_price': 5000, 'unit': 'Pcs'},
            'Plat Strip 3mm': {'base_price': 180000, 'unit': 'Lbr'},
            'Besi WF 150x100': {'base_price': 980000, 'unit': 'Btg'},
            'Pipa Galvanis 1"': {'base_price': 75000, 'unit': 'Btg'},
            'Kawat Las 2.6mm': {'base_price': 65000, 'unit': 'Kg'}
        }

        # Customer types and patterns
        self.customer_retail = [
            '-R- CASH', '-R- ACIN', '-R- ACENG', '-R- AHONG', '-R- ANAS',
            '-R- FERRY', '-R- HERI', '-R- IRNA', '-R- JAJA', '-R- NANO'
        ]

        self.customer_grosir = [
            '-G- CASH', '-G- MIDI/SARMIDI', '-G- BERLIANA POWER'
        ]

        self.customer_proyek = [
            '-P- CASH', '-P- AGUS', '-P- DETA JAYA', '-P- ESO', '-P- BOY',
            '-P- RONI', '-P- UJANG', '-P- WARTO'
        ]

        # Payment methods
        self.payment_methods = [
            'CASH', 'TRF', 'DEBIT BCA', 'TRF BCA', 'TRF MANDIRI',
            'BAYAR DI TEMPAT', 'TEMPO'
        ]

    def generate_invoice_number(self, date: datetime, sequence: int) -> str:
        """Generate invoice number format: FP25-11-0001"""
        year = date.strftime('%y')
        month = date.strftime('%m')
        return f"FP{year}-{month}-{sequence:04d}"

    def select_customer(self) -> Tuple[str, str]:
        """Select random customer and type"""
        customer_type = random.choices(
            ['retail', 'grosir', 'proyek'],
            weights=[0.6, 0.2, 0.2]
        )[0]

        if customer_type == 'retail':
            customer = random.choice(self.customer_retail)
        elif customer_type == 'grosir':
            customer = random.choice(self.customer_grosir)
        else:
            customer = random.choice(self.customer_proyek)

        return customer, customer_type

    def generate_items(self, customer_type: str, num_items: int = None) -> List[Dict]:
        """Generate items for invoice"""
        if num_items is None:
            # Retail: 1-3 items, Grosir: 2-5 items, Proyek: 3-7 items
            if customer_type == 'retail':
                num_items = random.randint(1, 3)
            elif customer_type == 'grosir':
                num_items = random.randint(2, 5)
            else:  # proyek
                num_items = random.randint(3, 7)

        items = []
        selected_products = random.sample(list(self.products.keys()), min(num_items, len(self.products)))

        for product_name in selected_products:
            product_info = self.products[product_name]

            # Quantity based on customer type
            if customer_type == 'retail':
                qty = random.randint(1, 5)
            elif customer_type == 'grosir':
                qty = random.randint(3, 15)
            else:  # proyek
                qty = random.randint(5, 20)

            base_price = product_info['base_price']

            # Add some price variation (±5%)
            price_variation = random.uniform(0.95, 1.05)
            unit_price = int(base_price * price_variation / 1000) * 1000  # Round to nearest 1000

            subtotal = qty * unit_price

            items.append({
                'nama_barang': product_name,
                'qty': qty,
                'unit': product_info['unit'],
                'harga_satuan': unit_price,
                'subtotal': subtotal
            })

        return items

    def inject_anomaly(self, items: List[Dict], anomaly_type: str = None) -> Tuple[List[Dict], bool, str]:
        
        if anomaly_type is None:
            # Random anomaly type
            anomaly_type = random.choice(['price_high', 'price_low', 'qty_unusual', 'calculation_error', 'none'])

        if anomaly_type == 'none' or not items:
            return items, False, 'normal'

        # Select random item to inject anomaly
        idx = random.randint(0, len(items) - 1)
        item = items[idx]

        if anomaly_type == 'price_high':
            # Increase price by 30-50%
            multiplier = random.uniform(1.3, 1.5)
            item['harga_satuan'] = int(item['harga_satuan'] * multiplier / 1000) * 1000
            item['subtotal'] = item['qty'] * item['harga_satuan']

        elif anomaly_type == 'price_low':
            # Decrease price by 20-40%
            multiplier = random.uniform(0.6, 0.8)
            item['harga_satuan'] = int(item['harga_satuan'] * multiplier / 1000) * 1000
            item['subtotal'] = item['qty'] * item['harga_satuan']

        elif anomaly_type == 'qty_unusual':
            # Very high quantity (retail with grosir quantity)
            item['qty'] = random.randint(50, 100)
            item['subtotal'] = item['qty'] * item['harga_satuan']

        elif anomaly_type == 'calculation_error':
            # Wrong subtotal calculation
            error_multiplier = random.uniform(0.8, 1.2)
            item['subtotal'] = int(item['subtotal'] * error_multiplier)

        items[idx] = item
        return items, True, anomaly_type

    def generate_transaction(
            self,
            date: datetime,
            sequence: int,
            inject_anomaly: bool = False,
            anomaly_type: str = None
    ) -> Dict:
        """Generate single transaction with items"""

        invoice_number = self.generate_invoice_number(date, sequence)
        customer, customer_type = self.select_customer()
        payment_method = random.choice(self.payment_methods)

        # Generate items
        items = self.generate_items(customer_type)

        # Inject anomaly if requested
        is_anomaly = False
        anomaly_desc = 'normal'

        if inject_anomaly:
            items, is_anomaly, anomaly_desc = self.inject_anomaly(items, anomaly_type)

        # Calculate totals
        total_before_ppn = sum(item['subtotal'] for item in items)
        ppn = total_before_ppn * 0.1
        total_after_ppn = total_before_ppn + ppn

        return {
            'invoice_number': invoice_number,
            'date': date,
            'customer': customer,
            'customer_type': customer_type,
            'payment_method': payment_method,
            'items': items,
            'total_before_ppn': total_before_ppn,
            'ppn': ppn,
            'total_after_ppn': total_after_ppn,
            'is_anomaly': is_anomaly,
            'anomaly_type': anomaly_desc
        }

    def generate_dataset(
            self,
            num_transactions: int = 100,
            start_date: datetime = None,
            anomaly_rate: float = 0.15
    ) -> pd.DataFrame:
        
        if start_date is None:
            start_date = datetime.now()

        all_items = []

        for i in range(num_transactions):
            # Random date within range (±7 days from start)
            date_offset = random.randint(-7, 7)
            trans_date = start_date + timedelta(days=date_offset)

            # Decide if this should be anomaly
            inject_anom = random.random() < anomaly_rate

            # Generate transaction
            transaction = self.generate_transaction(
                trans_date,
                i + 1,
                inject_anomaly=inject_anom
            )

            # Convert to item-level records
            for item in transaction['items']:
                record = {
                    'nomor_faktur': transaction['invoice_number'],
                    'tanggal': trans_date.strftime('%d %b %Y'),
                    'customer': transaction['customer'],
                    'customer_type': transaction['customer_type'],
                    'payment_method': transaction['payment_method'],
                    'nama_barang': f"{item['nama_barang']} {item['qty']}x",
                    'jumlah': item['qty'],
                    'unit': item['unit'],
                    'harga_satuan': item['harga_satuan'],
                    'total_barang': item['subtotal'],
                    'total_transaksi': transaction['total_after_ppn'],
                    'label_anomali': 1 if transaction['is_anomaly'] else 0,
                    'anomaly_type': transaction['anomaly_type']
                }
                all_items.append(record)

        df = pd.DataFrame(all_items)
        return df

    def generate_rekap_summary(self, df: pd.DataFrame) -> pd.DataFrame:
        
        # Group by invoice
        rekap = df.groupby(['nomor_faktur', 'tanggal', 'customer', 'payment_method']).agg({
            'total_transaksi': 'first',  # Same for all items in invoice
            'label_anomali': 'max'  # If any item is anomaly, mark invoice as anomaly
        }).reset_index()

        # Calculate jumlah (before PPN)
        rekap['jumlah'] = rekap['total_transaksi'] / 1.1

        # Rename columns to match REKAP format
        rekap = rekap.rename(columns={
            'total_transaksi': 'nilai_faktur',
            'payment_method': 'keterangan'
        })

        # Select final columns
        rekap = rekap[[
            'nomor_faktur', 'customer', 'keterangan',
            'tanggal', 'jumlah', 'nilai_faktur', 'label_anomali'
        ]]

        return rekap


class InvoicePDFGenerator:

    def __init__(self):
        self.page_width, self.page_height = A4
        self.margin = 15 * mm

    def generate_invoice_pdf(self, transaction: Dict) -> bytes:

        buffer = io.BytesIO()
        c = canvas.Canvas(buffer, pagesize=A4)

        # Header
        c.setFont("Helvetica-Bold", 14)
        c.drawString(self.margin, self.page_height - 20 * mm, "CV. SINAR BAJA MANDIRI STEEL")

        c.setFont("Helvetica", 10)
        c.drawString(self.margin, self.page_height - 25 * mm, "Gudang PORIS")

        c.setFont("Helvetica-Bold", 12)
        c.drawString(self.page_width / 2, self.page_height - 20 * mm, "FAKTUR PENJUALAN")

        # Invoice info
        c.setFont("Helvetica", 10)
        y_pos = self.page_height - 35 * mm

        c.drawString(self.margin, y_pos, f"No. : {transaction['invoice_number']}")
        c.drawString(self.page_width - 100 * mm, y_pos, f"Tgl : {transaction['date'].strftime('%d %b %Y')}")

        y_pos -= 5 * mm
        c.drawString(self.margin, y_pos, f"Jam Cetak : {transaction['date'].strftime('%H:%M:%S')}")

        y_pos -= 7 * mm
        c.drawString(self.margin, y_pos, f"KIRIM KE : {transaction['customer']}")
        c.drawString(self.page_width - 100 * mm, y_pos, "GARUDA")

        # Table
        y_pos -= 10 * mm

        # Table header
        table_data = [['No', 'Nama Barang', 'Qty', 'Unit', 'Harga@', 'Jumlah']]

        # Table rows
        for idx, item in enumerate(transaction['items'], 1):
            table_data.append([
                str(idx),
                item['nama_barang'][:40],  # Truncate long names
                str(item['qty']),
                item['unit'],
                f"{item['harga_satuan']:,}",
                f"{item['subtotal']:,}"
            ])

        # Create table
        table = Table(table_data, colWidths=[15 * mm, 80 * mm, 15 * mm, 15 * mm, 30 * mm, 30 * mm])

        table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), colors.grey),
            ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
            ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
            ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
            ('FONTSIZE', (0, 0), (-1, 0), 9),
            ('BOTTOMPADDING', (0, 0), (-1, 0), 8),
            ('BACKGROUND', (0, 1), (-1, -1), colors.beige),
            ('GRID', (0, 0), (-1, -1), 1, colors.black),
            ('FONTNAME', (0, 1), (-1, -1), 'Helvetica'),
            ('FONTSIZE', (0, 1), (-1, -1), 8),
            ('ALIGN', (1, 1), (1, -1), 'LEFT'),  # Align item names to left
        ]))

        # Draw table
        table.wrapOn(c, self.page_width, self.page_height)
        table_height = table._height
        table.drawOn(c, self.margin, y_pos - table_height)

        # Total
        y_pos = y_pos - table_height - 10 * mm

        c.setFont("Helvetica", 9)
        c.drawString(self.margin, y_pos,
                     "Terbilang : " + self.number_to_words(int(transaction['total_after_ppn'])) + " Rupiah")

        c.setFont("Helvetica-Bold", 11)
        c.drawRightString(self.page_width - self.margin, y_pos, f"Total : {int(transaction['total_after_ppn']):,}")

        # Footer
        y_pos -= 15 * mm
        c.setFont("Helvetica", 8)
        c.drawString(self.margin, y_pos, "Keterangan: TRF")
        c.drawString(self.margin, y_pos - 3 * mm, "Barang sudah di TERIMA & di PERIKSA dengan BAIK & BENAR.")
        c.drawString(self.margin, y_pos - 6 * mm, "Barang yg sudah di beli TIDAK DAPAT di tukar / di kembalikan")

        c.drawString(self.margin, y_pos - 12 * mm, "Harga sudah termasuk PPN")
        c.drawString(self.margin, y_pos - 15 * mm, "PEMBAYARAN TRF KE REKENING BCA : 658 - 114 - 7888")
        c.drawString(self.margin, y_pos - 18 * mm, "a/n : SINAR BAJA MANDIRI STEEL")

        c.showPage()
        c.save()

        buffer.seek(0)
        return buffer.getvalue()

    def number_to_words(self, num: int) -> str:
        
        if num == 0:
            return "nol"

        # Simplified version - just return "Satu juta dua ratus..." format
        millions = num // 1000000
        thousands = (num % 1000000) // 1000
        hundreds = num % 1000

        words = []
        if millions > 0:
            words.append(f"{millions} juta")
        if thousands > 0:
            words.append(f"{thousands} ribu")
        if hundreds > 0:
            words.append(f"{hundreds}")

        return " ".join(words)


# Helper functions for easy usage
def generate_test_dataset(
        num_transactions: int = 100,
        anomaly_rate: float = 0.15,
        output_format: str = 'dataframe'
) -> pd.DataFrame:
    
    generator = DataGenerator(seed=42)
    df = generator.generate_dataset(num_transactions, anomaly_rate=anomaly_rate)

    if output_format == 'csv':
        return df.to_csv(index=False)
    return df


def generate_test_rekap(df: pd.DataFrame) -> pd.DataFrame:
    
    generator = DataGenerator()
    return generator.generate_rekap_summary(df)


def generate_invoice_pdfs(df: pd.DataFrame, output_dir: str = 'test_invoices'):
    
    import os

    os.makedirs(output_dir, exist_ok=True)

    pdf_generator = InvoicePDFGenerator()
    data_generator = DataGenerator()

    # Group by invoice
    invoices = df.groupby('nomor_faktur')

    for invoice_no, group in invoices:
        # Convert to transaction format
        transaction = {
            'invoice_number': invoice_no,
            'date': pd.to_datetime(group['tanggal'].iloc[0]),
            'customer': group['customer'].iloc[0],
            'items': []
        }

        for _, row in group.iterrows():
            # Extract qty from nama_barang (format: "Product Name Nx")
            nama_parts = row['nama_barang'].rsplit(' ', 1)
            nama_bersih = nama_parts[0]
            qty = row['jumlah']

            transaction['items'].append({
                'nama_barang': nama_bersih,
                'qty': qty,
                'unit': row.get('unit', 'Pcs'),
                'harga_satuan': row['harga_satuan'],
                'subtotal': row['total_barang']
            })

        transaction['total_before_ppn'] = group['total_barang'].sum()
        transaction['ppn'] = transaction['total_before_ppn'] * 0.1
        transaction['total_after_ppn'] = transaction['total_before_ppn'] * 1.1

        # Generate PDF
        pdf_bytes = pdf_generator.generate_invoice_pdf(transaction)

        # Save
        pdf_path = os.path.join(output_dir, f"{invoice_no}.pdf")
        with open(pdf_path, 'wb') as f:
            f.write(pdf_bytes)

    print(f"✅ Generated {len(invoices)} invoice PDFs in {output_dir}/")