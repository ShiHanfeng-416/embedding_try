import jieba
from loadData import load_chapters

def tokenize(text):
    # 去掉空白，jieba 切词，过滤单字和标点
    words = jieba.lcut(text) # lcut 精确模式，返回一个列表
    return [w for w in words if len(w.strip()) > 1]

def tokenize_chapters(chapters):
    # 对每一章进行切词
    return [tokenize(ch["text"]) for ch in chapters]

if __name__ == "__main__":
    sentences = tokenize_chapters(load_chapters())
    print(f"句子数: {len(sentences)}")
    print("示例:", sentences[0][:20])