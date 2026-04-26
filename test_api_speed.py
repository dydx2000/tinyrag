"""测试百炼API响应速度"""
import time
from openai import OpenAI

def test_api_speed():
    print("=" * 70)
    print("测试百炼API响应速度")
    print("=" * 70)

    api_key = "sk-ff36ba8f871e4b2bbb60635c0b85124d"
    base_url = "https://dashscope.aliyuncs.com/compatible-mode/v1"

    client = OpenAI(api_key=api_key, base_url=base_url)

    # 测试不同参数
    tests = [
        {"name": "快速模式", "max_tokens": 100, "temperature": 0.1},
        {"name": "平衡模式", "max_tokens": 256, "temperature": 0.3},
        {"name": "完整模式", "max_tokens": 512, "temperature": 0.7},
    ]

    system_msg = "你是知识问答助手，请简洁回答问题（50字以内）"
    user_msg = "什么是机器学习？"

    for test in tests:
        print(f"\n测试: {test['name']}")
        print(f"  max_tokens={test['max_tokens']}, temperature={test['temperature']}")

        times = []
        for i in range(3):
            start = time.time()
            try:
                response = client.chat.completions.create(
                    model="qwen3.5-27b",
                    messages=[
                        {"role": "system", "content": system_msg},
                        {"role": "user", "content": user_msg}
                    ],
                    max_tokens=test['max_tokens'],
                    temperature=test['temperature'],
                    timeout=30.0
                )
                elapsed = time.time() - start
                times.append(elapsed)
                output_len = len(response.choices[0].message.content)
                print(f"  第{i+1}次: {elapsed:.2f}s, 输出{output_len}字")
            except Exception as e:
                print(f"  第{i+1}次: 失败 - {e}")

        if times:
            avg = sum(times) / len(times)
            print(f"  平均: {avg:.2f}s")

    print("\n" + "=" * 70)

if __name__ == "__main__":
    test_api_speed()