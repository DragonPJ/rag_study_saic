def print_usage_tokens(ai_message):
    if hasattr(ai_message, 'usage_metadata') and ai_message.usage_metadata:
        usage = ai_message.usage_metadata
        # print(type(ai_message.response_metadata), ai_message.response_metadata.keys())
        # <class 'dict'> dict_keys(['token_usage', 'model_provider', 'model_name', 'system_fingerprint', 'id', 'finish_reason', 'logprobs'])
        model = ai_message.response_metadata["model_name"]
        print(
            f"\n[{model} Token 统计] 输入: {usage.get('input_tokens')}, "
            f"输出: {usage.get('output_tokens')},"
            f" 总计: {usage.get('total_tokens')}")
    return ai_message

# response_metadata={'token_usage': {
# 'completion_tokens': 676, 'prompt_tokens': 27204, 'total_tokens': 27880, 'completion_tokens_details': None,
# 'prompt_tokens_details': {'audio_tokens': 0, 'cached_tokens': 0, 'cache_creation_input_tokens': 0, 'cache_read_input_tokens': 0}},
# 'model_provider': 'openai', 'model_name': 'xiaomimimo/mimo-v2-flash', 'system_fingerprint': '', 'id': '4fb84a3a575ad1e279b8ed2c5dfec35c', 'finish_reason': 'stop', 'logprobs': None} id='lc_run--019b91f8-30ba-73c3-9482-0b2234d60e9c-0'
# usage_metadata={'input_tokens': 27204, 'output_tokens': 676, 'total_tokens': 27880, 'input_token_details': {'audio': 0, 'cache_read': 0}, 'output_token_details': {}