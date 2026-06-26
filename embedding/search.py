import numpy as np
import faiss
from gensim.models import Word2Vec
from selfTokenize import tokenize_chapters
from loadData import load_chapters
from pathlib import Path
import jieba


def text_to_vector(model, words):
    # 向量化；np.mean求平均会导致丢失词序，BoW的通病，需要transformer才会解决
    vecs = [model.wv[w] for w in words if w in model.wv]
    if not vecs:
        return None
    return np.mean(vecs, axis=0).astype("float32")

def build_index(model, chapters_tokenized):
    # 遍历每一章，向量化，然后构建索引
    vectors = []
    valid_ids = []
    for i, words in enumerate(chapters_tokenized):
        v = text_to_vector(model, words)
        if v is not None:
            vectors.append(v)
            valid_ids.append(i)

    matrix = np.vstack(vectors)
    index = faiss.IndexFlatL2(matrix.shape[1])  # L2 距离
    index.add(matrix)
    return index, valid_ids

def search(model, index, valid_ids, query, chapters, top_k=5):
    q_words = jieba.lcut(query)
    q_vec = text_to_vector(model, q_words)
    if q_vec is None:
        return []
    q_vec = q_vec.reshape(1, -1)
    distances, indices = index.search(q_vec, top_k)
    results = []
    for dist, idx in zip(distances[0], indices[0]):
        ch_idx = valid_ids[idx]
        results.append((chapters[ch_idx]["file"], float(dist)))
    return results

if __name__ == "__main__":
    # 加载 model、chapters，建 index
    model = Word2Vec.load(str(Path(__file__).parent / "output" / "word2vec.model"))
    chapters = load_chapters()
    index, valid_ids = build_index(model, tokenize_chapters(chapters))
    # 试几个查询：
    for q in ["孙悟空大闹天宫", "火焰山芭蕉扇", "女儿国"]:
        print(q, "->", search(model, index, valid_ids, q, chapters))

    # 输出分析：女儿国可能被jieba切分，导致不在词表，无法命中