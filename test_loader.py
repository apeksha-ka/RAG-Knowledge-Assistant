from utils.document_loader import load_pdf


file_path = "documents/sample (1).pdf"

text = load_pdf(file_path)

print(text)