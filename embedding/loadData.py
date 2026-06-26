from pathlib import Path 

DATA_DIR = Path(__file__).parent / 'data'

def load_chapters():
    chapters = []
    for path in sorted(DATA_DIR.glob("*.txt")):
        # 遍历所有 txt 文件，按顺序读取
        text = path.read_text(encoding="utf-8")
        chapters.append({"file": path.name, "text": text})
    return chapters

if __name__ == "__main__":
    chapters = load_chapters()
    print(f"共 {len(chapters)} 回")
    print(chapters[0]["file"])
    print(chapters[0]["text"][:200])