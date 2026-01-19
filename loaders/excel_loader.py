import pandas as pd
from langchain_core.documents import Document

"""使用pandas读取excel表，然后一行分为一个document对象，直接将列字段拼接起来"""
def load_excel_line(excel_path: str):
    df = pd.read_excel(excel_path)
    documents = []

    for idx, row in df.iterrows():
        lines = []
        # 按列顺序遍历，保证稳定性
        for col in df.columns:
            value = row[col]
            # 标出空值
            if pd.isna(value):
                value = "空值"
            lines.append(f"{col}: {value}")
        content = "，".join(lines)

        doc = Document(
            page_content=content,
            metadata={"source":f'{excel_path} 第{idx + 1}行'}
        )
        documents.append(doc)
    return documents

"""使用pandas读取excel表，然后一列分为一个document对象，直接将列字段拼接起来"""

def load_excel_column_cleaned(excel_path: str):
    df = pd.read_excel(excel_path)
    documents = []

    key_col_name = df.columns[0]
    car_model_columns = df.columns[1:]

    # 定义符号替换字典（注意：要包含全角/半角符号，以及不同类型的横杠）
    symbol_map = {
        "●": "【标配】",
        "○": "【选配】",
        "-": "无此配置",
        "–": "无此配置",  # EN DASH
        "—": "无此配置"  # EM DASH
    }

    for car_model in car_model_columns:
        lines = []
        lines.append(f"车型名称: {car_model}")

        for idx, row in df.iterrows():
            config_key = row[key_col_name]
            config_value = row[car_model]

            if pd.isna(config_key):
                continue

            val_str = str(config_value).strip()

            if pd.isna(config_value) or val_str == "nan":
                val_str = "无此配置"

            if val_str in symbol_map:
                val_str = symbol_map[val_str]
            else:
                for symbol, text in symbol_map.items():
                    if symbol in val_str:
                        val_str = val_str.replace(symbol, f" {text} ")

            config_key = str(config_key).strip()
            val_str = val_str.strip().replace("\n", " ")

            lines.append(f"{config_key}: {val_str}")

        content = "\n".join(lines)

        doc = Document(
            page_content=content,
            metadata={"source":f'{excel_path} '}
        )
        documents.append(doc)

    return documents