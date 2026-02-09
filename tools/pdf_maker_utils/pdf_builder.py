from matplotlib.backends.backend_pdf import PdfPages

class PDFReport:
    def __init__(self, output):
        self.output = output
        self.pages = []

    def add(self, page):
        self.pages.append(page)

    def build(self):
        with PdfPages(self.output) as pdf:
            for page in self.pages:
                page.render(pdf)