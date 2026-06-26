from gensim.models import Word2Vec
from pathlib import Path
from selfTokenize import tokenize_chapters
from loadData import load_chapters

OUTPUT_DIR = Path(__file__).parent / "output"

def train_word2vec(sentences):
    model = Word2Vec(
        # gensim的Word2Vec模型，输入是一个列表，每个元素是一个句子，每个句子是一个列表，每个元素是一个词
        sentences=sentences,
        vector_size=100,   # 向量维度，可先 100
        window=5,          # 上下文窗口
        min_count=2,       # 至少出现 2 次才学
        workers=4,
        sg=1,              # 1=Skip-gram，0=CBOW
    )
    return model

if __name__ == "__main__":
    sentences = tokenize_chapters(load_chapters())
    model = train_word2vec(sentences)
    model.save(str(OUTPUT_DIR / "word2vec.model"))
    print("词汇量:", len(model.wv))