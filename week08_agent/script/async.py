import asyncio

async def task1():
    await asyncio.sleep(1)
    return "task 1 complete"

async def task2():
    await asyncio.sleep(1)
    return "task 2 complete"

async def main():

    # 顺序执行
    result = await task1()
    result = await task2()

    # 并发执行
    result = await asyncio.gather(
        task1(),
        task2()
    )

if __name__ == "__main__":
    asyncio.run(main())