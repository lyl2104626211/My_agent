import os
from typing import Optional

from serpapi import SerpApiClient
from tavily import TavilyClient

from tools.base import BaseTool, ToolParams


class SearchTool(BaseTool):
    """智能混合搜索工具

    支持多种搜索引擎后端，智能选择最佳搜索源:
    1. 混合模式 (hybrid) - 优先 Tavily，失败时回退 SerpApi
    2. Tavily API (tavily) - 专业 AI 搜索
    3. SerpApi (serpapi) - 传统 Google 搜索
    """

    name = "search"
    description = (
        "智能网页搜索引擎，支持混合搜索模式，自动选择最佳搜索源。"
        "输入搜索关键词即可获取结果。"
    )

    def __init__(
        self,
        backend: str = "hybrid",
        tavily_key: Optional[str] = None,
        serpapi_key: Optional[str] = None,
    ):
        super().__init__()
        self.backend = backend
        self.tavily_key = tavily_key or os.getenv("TAVILY_API_KEY")
        self.serpapi_key = serpapi_key or os.getenv("SERPAPI_API_KEY")
        self.available_backends: list[str] = []
        self._tavily_client: Optional[TavilyClient] = None
        self._setup_backends()
        print(
            f"[SearchTool] init done, backend={self.backend}, "
            f"available={self.available_backends or '(none)'}"
        )

    # ------------------------------------------------------------------
    # 后端检测
    # ------------------------------------------------------------------

    def _setup_backends(self) -> None:
        """检测哪些搜索后端可用。"""
        if self.tavily_key:
            self.available_backends.append("tavily")
            self._tavily_client = TavilyClient(api_key=self.tavily_key)

        if self.serpapi_key:
            self.available_backends.append("serpapi")

    # ------------------------------------------------------------------
    # 工具入口
    # ------------------------------------------------------------------

    def run(self, params: ToolParams) -> str:
        query = params.get("query") or params.get("input", "")
        if not query:
            return "Error: missing search query."

        if self.backend == "hybrid":
            return self._search_hybrid(str(query))
        elif self.backend == "tavily":
            return self._search_tavily(str(query))
        elif self.backend == "serpapi":
            return self._search_serpapi(str(query))
        else:
            return f"Error: unknown backend '{self.backend}'."

    # ------------------------------------------------------------------
    # 混合搜索 — 融合多个搜索源的数据
    # ------------------------------------------------------------------

    def _search_hybrid(self, query: str) -> str:
        """混合搜索：同时查询 Tavily 和 SerpApi，融合双方结果。

        策略：
        1. Tavily 提供 AI 摘要 + 相关链接（深层次语义理解）
        2. SerpApi 提供 Google 直接答案 / 知识图谱（结构化事实）
        3. 融合去重，给出一份综合回答
        """
        tavily_result = None
        serpapi_result = None

        if "tavily" in self.available_backends:
            try:
                tavily_result = self._fetch_tavily_raw(query)
            except Exception as e:
                print(f"[SearchTool] Tavily 搜索失败: {e}")

        if "serpapi" in self.available_backends:
            try:
                serpapi_result = self._fetch_serpapi_raw(query)
            except Exception as e:
                print(f"[SearchTool] SerpApi 搜索失败: {e}")

        if not tavily_result and not serpapi_result:
            return (
                "没有可用的搜索源，或所有搜索源均失败。"
                "请配置 TAVILY_API_KEY 和 SERPAPI_API_KEY 环境变量。\n"
                "获取地址: https://tavily.com/ | https://serpapi.com/"
            )

        return self._merge_results(query, tavily_result, serpapi_result)

    def _fetch_tavily_raw(self, query: str) -> dict:
        """获取 Tavily 原始结果。"""
        return self._tavily_client.search(
            query=query,
            search_depth="basic",
            include_answer=True,
            max_results=5,
        )

    def _fetch_serpapi_raw(self, query: str) -> dict:
        """获取 SerpApi 原始结果。"""
        params = {
            "engine": "google",
            "q": query,
            "api_key": self.serpapi_key,
            "gl": "cn",
            "hl": "zh-cn",
        }
        client = SerpApiClient(params)
        return client.get_dict()

    def _merge_results(
        self, query: str, tavily: dict | None, serpapi: dict | None
    ) -> str:
        """融合 Tavily 和 SerpApi 的搜索结果。"""
        parts: list[str] = []

        # ── 1. AI 摘要（来自 Tavily） ──
        if tavily and tavily.get("answer"):
            parts.append(f"[AI 摘要] {tavily['answer']}")

        # ── 2. 结构化答案（来自 SerpApi） ──
        if serpapi:
            direct_answer = self._extract_serpapi_direct_answer(serpapi)
            if direct_answer:
                parts.append(f"[直接答案] {direct_answer}")

        # ── 3. 融合链接列表（去重） ──
        merged_links = self._merge_link_results(tavily, serpapi)
        if merged_links:
            parts.append("[相关链接]")
            parts.extend(merged_links)

        if not parts:
            return f"No search results found for '{query}'."

        return "\n\n".join(parts)

    def _extract_serpapi_direct_answer(self, results: dict) -> str | None:
        """从 SerpApi 结果中提取结构化直接答案。"""
        if "answer_box_list" in results:
            return "\n".join(results["answer_box_list"])
        if "answer_box" in results and "answer" in results["answer_box"]:
            return results["answer_box"]["answer"]
        if "knowledge_graph" in results and "description" in results["knowledge_graph"]:
            return results["knowledge_graph"]["description"]
        return None

    def _merge_link_results(
        self, tavily: dict | None, serpapi: dict | None
    ) -> list[str]:
        """融合去重 Tavily 和 SerpApi 的链接结果。"""
        seen_urls: set[str] = set()
        links: list[str] = []
        idx = 0

        # Tavily 结果优先（通常质量更高）
        for item in (tavily or {}).get("results", []):
            url = item.get("url", "")
            if url and url not in seen_urls:
                idx += 1
                seen_urls.add(url)
                title = item.get("title", "")
                content = (item.get("content") or "")[:200]
                links.append(f"[{idx}] {title}\n    {content}...\n    来源: {url}")

        # SerpApi 补充结果
        for item in (serpapi or {}).get("organic_results", [])[:5]:
            url = item.get("link", "")
            if url and url not in seen_urls:
                idx += 1
                seen_urls.add(url)
                title = item.get("title", "")
                snippet = (item.get("snippet") or "")[:200]
                links.append(f"[{idx}] {title}\n    {snippet}...\n    来源: {url}")

        return links

    # ------------------------------------------------------------------
    # Tavily 搜索
    # ------------------------------------------------------------------

    def _search_tavily(self, query: str) -> str:
        """使用 Tavily API 搜索。"""
        if not self._tavily_client:
            return "Error: Tavily client not initialized."

        response = self._tavily_client.search(
            query=query,
            search_depth="basic",
            include_answer=True,
            max_results=3,
        )

        result_parts = [f"[Tavily AI 搜索结果] {response.get('answer', '未找到直接答案')}\n"]

        for i, item in enumerate(response.get("results", [])[:3], 1):
            result_parts.append(f"[{i}] {item.get('title', '')}")
            result_parts.append(f"    {item.get('content', '')[:200]}...")
            result_parts.append(f"    来源: {item.get('url', '')}\n")

        return "\n".join(result_parts)

    # ------------------------------------------------------------------
    # SerpApi 搜索
    # ------------------------------------------------------------------

    def _search_serpapi(self, query: str) -> str:
        """使用 SerpApi 进行 Google 搜索。"""
        if not self.serpapi_key:
            return "Error: SERPAPI_API_KEY is not configured."

        params = {
            "engine": "google",
            "q": query,
            "api_key": self.serpapi_key,
            "gl": "cn",
            "hl": "zh-cn",
        }

        client = SerpApiClient(params)
        results = client.get_dict()

        # 优先返回结构化答案
        if "answer_box_list" in results:
            return "\n".join(results["answer_box_list"])
        if "answer_box" in results and "answer" in results["answer_box"]:
            return results["answer_box"]["answer"]
        if "knowledge_graph" in results and "description" in results["knowledge_graph"]:
            return results["knowledge_graph"]["description"]

        # 回退到有机搜索结果摘要
        if "organic_results" in results and results["organic_results"]:
            snippets = [
                f"[{i + 1}] {item.get('title', '')}\n{item.get('snippet', '')}"
                for i, item in enumerate(results["organic_results"][:3])
            ]
            return "\n\n".join(snippets)

        return f"No search results found for '{query}'."
