from dotenv import load_dotenv, find_dotenv
from langchain.chat_models import init_chat_model
import os
from typing import List, Dict


class MyAgent:
    def __init__(self, model_name: str=None) -> None:
        load_dotenv(find_dotenv())
        self.model = model_name if model_name else os.environ.get("MODEL_NAME")
        self.client = init_chat_model(
            model=self.model,
            temperature=os.environ.get("TEMPERATURE"),
            openai_api_key=os.environ.get("DEEPSEEK_API_KEY"),
            openai_api_base="https://api.deepseek.com",
        )
        self.provider = "openai:deepseek-chat"

    def get_client(self) -> init_chat_model:
        return self.client

    def think(self, messages: List[Dict[str, str]]) -> str:
        """同步流式调用"""
        try:
            content = []
            for chunk in self.client.stream(messages):
                if chunk.content:
                    content.append(chunk.content)
            return "".join(content)
        except Exception as e:
            return f"流式调用出错: {e}"

    async def athink(self, messages: List[Dict[str, str]]) -> str:
        """异步流式调用"""
        try:
            content = []
            async for chunk in self.client.astream(messages):
                if chunk.content:
                    content.append(chunk.content)
            return "".join(content)
        except Exception as e:
            return f"流式调用出错: {e}"
        
    def invoke(self, messages: List[Dict[str, str]],**kwargs) -> str:
        """非流式调用"""
        try:
            response = self.client.invoke(messages, **kwargs)
            return response.content
        except Exception as e:
            return f"调用出错: {e}"