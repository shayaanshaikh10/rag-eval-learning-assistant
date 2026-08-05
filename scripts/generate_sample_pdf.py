from fpdf import FPDF
import os

pdf = FPDF()
pdf.add_page()
pdf.set_font("Arial", size=15)

text = """
Course Lecture: Introduction to Cellular Biology

Professor: John Doe

1. The Mitochondria
The primary function of a mitochondria is cellular respiration and energy production. It acts as the powerhouse of the cell, generating most of the cell's supply of adenosine triphosphate (ATP), used as a source of chemical energy.

2. Thermodynamics in Biology
Biological systems are governed by the laws of thermodynamics. The three laws of thermodynamics are: 
1) Energy cannot be created or destroyed, only transformed.
2) The entropy of an isolated system always increases.
3) The entropy of a system approaches a constant value as temperature approaches absolute zero.

3. Photosynthesis
Photosynthesis is the process by which green plants and some other organisms use sunlight to synthesize foods from carbon dioxide and water. Photosynthesis in plants generally involves the green pigment chlorophyll and generates oxygen as a byproduct.
"""

# add text, handling newlines
for line in text.split('\n'):
    pdf.cell(200, 10, txt=line, ln=1, align='L')

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
data_dir = os.path.join(BASE_DIR, "data")
os.makedirs(data_dir, exist_ok=True)
out_path = os.path.join(data_dir, "sample_lecture.pdf")
pdf.output(out_path)
print(f"Created {out_path}")
