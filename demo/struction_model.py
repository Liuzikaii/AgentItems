"""
定义返回结构模型
"""
from typing import Optional, TypedDict, Annotated

from openai.types.chat.chat_completion_message import Annotation
from pydantic import BaseModel, Field

class Food(BaseModel):
    name: str = Field(description="食物名称")
    price: float = Field(description="食物价格")
    description: Optional[str] = Field(description="食物描述")
    is_vegetarian: bool = Field(description="是否为素食")

class Menu(BaseModel):
    date: str = Field(description="菜单日期")
    items: list[Food] = Field(description="食物列表")

class TypeDictFood(TypedDict):
    name: Annotated[str, "食物名称"]
    price: Annotated[float, "食物价格"]
    description: Annotated[str, "食物描述"]
    is_vegetarian: Annotated[bool, "是否为素食"]

class TypeDictMenu(TypedDict):
    date: Annotated[str, "菜单日期"]
    items: Annotated[list[TypeDictFood], "食物列表"]

def get_jsonschema():
    json_schema = {
        "title": "Menu",
        "description": "菜单",
        "type": "object",
        "properties": {
            "date": { 
                "type": "string",
                "description": "菜单日期"
            },
            "items": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "name": {
                            "type": "string",
                            "description": "食物名称"
                        },
                        "price": {
                            "type": "number",
                            "description": "食物价格"
                        },
                        "description": {
                            "type": "string",
                            "description": "食物描述"
                        },
                        "is_vegetarian": {
                            "type": "boolean",
                            "description": "是否为素食"
                        }
                    },
                    "required": ["name", "price", "is_vegetarian"]
                },
                "description": "食物列表"
            }
        },
        "required": ["date", "items"]
    }
    return json_schema