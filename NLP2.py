import math
import jieba


# TF-IDF类
class TfIdfCalculator:
    def __init__(self, docs):
        self.docs = docs
        self.word_set = set(word for doc in docs for word in jieba.cut(doc))
        #创建字典
        self.tf = {}
        self.idf = {}
        self.tfidf = {}
        #计算tf,idf,tfidf的值
        self._calculate_tf()
        self._calculate_idf()
        self._calculate_tfidf()

    def _calculate_tf(self):
        # 计算每个TF(词频)
        for doc in self.docs:
            self.tf[doc] = {} 
            for word in jieba.cut(doc):
                self.tf[doc][word] = self.tf[doc].get(word, 0) + 1
            total_words = len(list(jieba.cut(doc)))
            for word in self.tf[doc]:
                self.tf[doc][word] = self.tf[doc][word] / total_words

    def _calculate_idf(self):
        # 计算 IDF (逆文档频率)
        total_docs = len(self.docs)
        for word in self.word_set:
            count = sum(1 for doc in self.docs if word in jieba.cut(doc)) # 包含某个词汇的文档数
            self.idf[word] = math.log(total_docs / (1 + count))

    def _calculate_tfidf(self):
        # 计算 TF-IDF (词频-逆文档频率)
        for doc in self.docs:
            self.tfidf[doc] = {}
            for word in jieba.cut(doc):
                self.tfidf[doc][word] = self.tf[doc][word] * self.idf[word]

    def get_keywords(self):
        # 获取每个文档的关键词
        keywords = {}
        for doc in self.docs:
            max_tfidf = max(self.tfidf[doc].values())
            keywords[doc] = [word for word in self.tfidf[doc] if self.tfidf[doc][word] == max_tfidf]
        return keywords


# 程序入口
if __name__ == "__main__":
    # 获取用户输入的三个句子
    doc1 = input("请输入第一个句子：")
    doc2 = input("请输入第二个句子：")
    doc3 = input("请输入第三个句子：")

    # 创建 TF-IDF 模型的实例
    calculator = TfIdfCalculator([doc1, doc2, doc3])

    # 循环遍历三个文档，打印每个词的 TF-IDF 值
    for doc in calculator.docs:
        print(f"\n '{doc}':")
        for word, value in calculator.tfidf[doc].items():
            print(f"'{word}', TF-IDF: {value:.17f}")

    # 打印每个文档的关键词
    keywords = calculator.get_keywords()
    for doc in calculator.docs:
        print(f"\n'{doc}' 的关键词: {', '.join(keywords[doc])}")