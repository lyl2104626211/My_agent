import os
from dataclasses import dataclass
from typing import Any, Dict, Optional

from dotenv import find_dotenv, load_dotenv


@dataclass
class MemoryConfig:
    """记忆系统统一配置，自动从 .env 文件加载。

    覆盖所有模块：
      - embedding.py   (DashScope 千问嵌入)
      - qdrant_store.py (Qdrant 向量库)
      - neo4j_store.py  (Neo4j 图库)
      - mysql_store.py (MySQL ORM 文档库)
      - working.py / episodic.py / semantic.py / perceptual.py
      - rag / pipeline.py
    """

    # ---- 嵌入服务 (DashScope 千问) ----
    dashscope_api_key: str = ""
    embedding_model: str = "text-embedding-v3"
    embedding_dim: int = 1024

    # ---- Qdrant 向量库 ----
    qdrant_host: str = "localhost"
    qdrant_port: int = 6333
    qdrant_api_key: str = ""
    qdrant_use_tls: bool = False
    qdrant_collection_episodic: str = "episodic_memory"
    qdrant_collection_semantic: str = "semantic_memory"
    qdrant_collection_perceptual: str = "perceptual_memory"
    qdrant_collection_documents: str = "rag_documents"

    # ---- Neo4j 图库 ----
    neo4j_uri: str = "bolt://localhost:7687"
    neo4j_username: str = "neo4j"
    neo4j_password: str = ""
    neo4j_database: str = "neo4j"

    # ---- MySQL 文档库 ----
    mysql_host: str = "localhost"
    mysql_port: int = 3306
    mysql_user: str = "root"
    mysql_password: str = ""
    mysql_database: str = "hello_agents"

    @property
    def mysql_url(self) -> str:
        return f"mysql+aiomysql://{self.mysql_user}:{self.mysql_password}@{self.mysql_host}:{self.mysql_port}/{self.mysql_database}"

    # ---- 工作记忆 ----
    working_memory_ttl: int = 3600

    # ---- 情景记忆 ----
    episodic_max_events: int = 10000
    working_memory_capacity: int = 50
    # ---- 语义记忆 ----
    semantic_top_k: int = 5

    # ---- 感知记忆 ----
    perceptual_enable_image: bool = True
    perceptual_enable_audio: bool = False

    # ---- RAG ----
    rag_chunk_size: int = 512
    rag_chunk_overlap: int = 50
    rag_top_k: int = 5
    rag_similarity_threshold: float = 0.7

    @classmethod
    def from_env(cls, env_file: Optional[str] = None) -> "MemoryConfig":
        """从 .env 文件加载配置，未设置的项使用默认值。"""
        if env_file:
            load_dotenv(env_file)
        else:
            load_dotenv(find_dotenv())

        return cls(
            # 嵌入
            dashscope_api_key=os.getenv("DASHSCOPE_API_KEY", ""),
            embedding_model=os.getenv("DASHSCOPE_EMBEDDING_MODEL", "text-embedding-v3"),
            embedding_dim=int(os.getenv("DASHSCOPE_EMBEDDING_DIM", "1024")),
            # Qdrant
            qdrant_host=os.getenv("QDRANT_HOST", "localhost"),
            qdrant_port=int(os.getenv("QDRANT_PORT", "6333")),
            qdrant_api_key=os.getenv("QDRANT_API_KEY", ""),
            qdrant_use_tls=os.getenv("QDRANT_USE_TLS", "false").lower() == "true",
            qdrant_collection_episodic=os.getenv("QDRANT_COLLECTION_EPISODIC", "episodic_memory"),
            qdrant_collection_semantic=os.getenv("QDRANT_COLLECTION_SEMANTIC", "semantic_memory"),
            qdrant_collection_perceptual=os.getenv("QDRANT_COLLECTION_PERCEPTUAL", "perceptual_memory"),
            qdrant_collection_documents=os.getenv("QDRANT_COLLECTION_DOCUMENTS", "rag_documents"),
            # Neo4j
            neo4j_uri=os.getenv("NEO4J_URI", "bolt://localhost:7687"),
            neo4j_username=os.getenv("NEO4J_USERNAME", "neo4j"),
            neo4j_password=os.getenv("NEO4J_PASSWORD", ""),
            neo4j_database=os.getenv("NEO4J_DATABASE", "neo4j"),
            # MySQL
            mysql_host=os.getenv("MYSQL_HOST", "localhost"),
            mysql_port=int(os.getenv("MYSQL_PORT", "3306")),
            mysql_user=os.getenv("MYSQL_USER", "root"),
            mysql_password=os.getenv("MYSQL_PASSWORD", ""),
            mysql_database=os.getenv("MYSQL_DATABASE", "hello_agents"),
            # 工作记忆
            working_memory_ttl=int(os.getenv("WORKING_MEMORY_TTL", "3600")),
            # 情景记忆
            episodic_max_events=int(os.getenv("EPISODIC_MAX_EVENTS", "10000")),
            # 语义记忆
            semantic_top_k=int(os.getenv("SEMANTIC_TOP_K", "5")),
            # 感知记忆
            perceptual_enable_image=os.getenv("PERCEPTUAL_ENABLE_IMAGE", "true").lower() == "true",
            perceptual_enable_audio=os.getenv("PERCEPTUAL_ENABLE_AUDIO", "false").lower() == "true",
            # RAG
            rag_chunk_size=int(os.getenv("RAG_CHUNK_SIZE", "512")),
            rag_chunk_overlap=int(os.getenv("RAG_CHUNK_OVERLAP", "50")),
            rag_top_k=int(os.getenv("RAG_TOP_K", "5")),
            rag_similarity_threshold=float(os.getenv("RAG_SIMILARITY_THRESHOLD", "0.7")),
        )

    def as_dict(self) -> Dict[str, Any]:
        """返回字典，方便传给子模块。"""
        return {
            "dashscope_api_key": self.dashscope_api_key,
            "embedding_model": self.embedding_model,
            "embedding_dim": self.embedding_dim,
            "qdrant_host": self.qdrant_host,
            "qdrant_port": self.qdrant_port,
            "qdrant_api_key": self.qdrant_api_key,
            "qdrant_use_tls": self.qdrant_use_tls,
            "qdrant_collections": {
                "episodic": self.qdrant_collection_episodic,
                "semantic": self.qdrant_collection_semantic,
                "perceptual": self.qdrant_collection_perceptual,
                "documents": self.qdrant_collection_documents,
            },
            "neo4j_uri": self.neo4j_uri,
            "neo4j_username": self.neo4j_username,
            "neo4j_password": self.neo4j_password,
            "neo4j_database": self.neo4j_database,
            "mysql_host": self.mysql_host,
            "mysql_port": self.mysql_port,
            "mysql_user": self.mysql_user,
            "mysql_database": self.mysql_database,
            "mysql_url": self.mysql_url,
            "working_memory_ttl": self.working_memory_ttl,
            "episodic_max_events": self.episodic_max_events,
            "semantic_top_k": self.semantic_top_k,
            "perceptual_enable_image": self.perceptual_enable_image,
            "perceptual_enable_audio": self.perceptual_enable_audio,
            "rag_chunk_size": self.rag_chunk_size,
            "rag_chunk_overlap": self.rag_chunk_overlap,
            "rag_top_k": self.rag_top_k,
            "rag_similarity_threshold": self.rag_similarity_threshold,
        }
