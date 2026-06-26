from gensim.models import Word2Vec
from pathlib import Path

model = Word2Vec.load(str(Path(__file__).parent / "output" / "word2vec.model"))

# 1. 查一个词有没有向量
print("悟空" in model.wv)

# 2. 找最相似的词
print(model.wv.most_similar("悟空", topn=10))
print(model.wv.most_similar("唐僧", topn=10))

# 3. 词之间的「类比」： king - man + woman ≈ queen 的中文版
print(model.wv.most_similar(positive=["孙悟空", "师父"], negative=["八戒"], topn=5))

# 4. 两个词的相似度（0~1，越大越像）
print(model.wv.similarity("悟空", "齐天大圣"))