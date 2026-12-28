from pydantic import BaseModel, Field


class User(BaseModel):
    id: int
    name: str = Field(min_length=2, max_length=10,
                      description="User name", examples=["Alice", "John"])
    age: int = Field(ge=0, le=120)


user = User(
    id=12,
    name='LLM',
    age='12'
)
print(user)
