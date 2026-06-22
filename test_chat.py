import asyncio
from backend.agent import chat

async def test():
    try:
        res = await chat("halo")
        print(res)
    except Exception as e:
        import traceback
        traceback.print_exc()

asyncio.run(test())
