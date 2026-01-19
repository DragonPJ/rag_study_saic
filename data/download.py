import pandas as pd
from bs4 import BeautifulSoup
import re

# 1. 请将你提供的源代码保存为 'source.html'，或者直接将 HTML 字符串赋值给 html_content
# 这里假设你已经把内容保存到了文件
try:
    with open("尚届H5配置表.html", "r", encoding="utf-8") as f:
        html_content = f.read()
except FileNotFoundError:
    print("请先将网页源代码保存为 source.html 文件")
    exit()

soup = BeautifulSoup(html_content, 'html.parser')

# 2. 提取表头（车型名称）
# 定位 class="mc-header-wrapper" 下面的 list
header_divs = soup.select('.mc-header-wrapper .list > div')
models = []
for div in header_divs:
    # 替换 <br> 为空格，并去除多余空白
    text = div.get_text(separator=" ", strip=True)
    models.append(text)

print(f"提取到车型: {models}")

# 3. 提取数据行
data_rows = []

# 提取价格行 (它在 header container 里，不在常规 content 里)
price_divs = soup.select('.header-containr .line:nth-of-type(2) .list > div')
if price_divs:
    prices = [div.get_text(strip=True) for div in price_divs]
    data_rows.append(["建议零售价"] + prices)

# 提取主体配置内容
# 网页结构是：一个类别标题(line-one)，后面跟着若干数据行(cp-sX)
# 我们遍历所有的 asking-content
contents = soup.select('.asking-content')

current_category = ""

for content in contents:
    # 检查是否是类别标题
    category_div = content.select_one('.line.line-one .line-head')
    if category_div:
        current_category = category_div.get_text(strip=True)
        continue

    # 检查是否是数据行
    lines = content.select('.line')
    for line in lines:
        # 跳过标题行
        if 'line-one' in line.get('class', []):
            continue

        # 提取配置名称
        head_div = line.select_one('.line-head')
        if not head_div:
            continue

        # 处理配置名称中的角标等
        feature_name = head_div.get_text(strip=True)

        # 提取配置值
        value_divs = line.select('.list > div')
        if not value_divs:
            continue

        row_values = []
        for val_div in value_divs:
            # get_text separator=' ' 保证换行符变成空格，防止挤在一起
            val_text = val_div.get_text(separator=" ", strip=True)
            row_values.append(val_text)

        # 组合：类别-配置名
        full_feature_name = f"{current_category}-{feature_name}" if current_category else feature_name

        # 确保列数对齐（防止有些行没有数据）
        if len(row_values) == len(models):
            data_rows.append([full_feature_name] + row_values)

# 4. 生成 DataFrame 并保存
columns = ["配置项"] + models
df = pd.DataFrame(data_rows, columns=columns)

output_file = "尚界H5配置表.xlsx"
df.to_excel(output_file, index=False)

print(f"成功！表格已保存为: {output_file}")