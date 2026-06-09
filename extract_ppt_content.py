from pptx import Presentation
import os

def extract_text(pptx_path):
    if not os.path.exists(pptx_path):
        print(f"File not found: {pptx_path}")
        return

    prs = Presentation(pptx_path)
    content = []
    
    for i, slide in enumerate(prs.slides):
        content.append(f"--- Slide {i+1} ---")
        for shape in slide.shapes:
            if hasattr(shape, "text"):
                content.append(shape.text)
        content.append("\n")
    
    return "\n".join(content)

if __name__ == "__main__":
    path = r"e:\college\4 sem\maths 4\Movie_Revenue_Regression_PPT.pptx"
    out_path = r"e:\college\4 sem\maths 4\ppt_content_extracted.txt"
    text = extract_text(path)
    if text:
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(text)
        print(f"Content extracted to {out_path}")
