from langchain_core.messages import AIMessage, HumanMessage, ToolMessage, SystemMessage

def patch_message(msg):
    if getattr(msg, "content", None) is None or not isinstance(msg.content, str) or msg.content == "":
        # Recreate the message with content="Tool call."
        if isinstance(msg, AIMessage):
            return AIMessage(content="Tool call.", **{k: v for k, v in msg.__dict__.items() if k != "content"})
        elif isinstance(msg, HumanMessage):
            return HumanMessage(content="Tool call.", **{k: v for k, v in msg.__dict__.items() if k != "content"})
        elif isinstance(msg, ToolMessage):
            return ToolMessage(content="Tool call.", **{k: v for k, v in msg.__dict__.items() if k != "content"})
        else:
            return msg  # default fallback
    return msg


messages = [SystemMessage(content='You are an expert medical AI assistant who can answer any medical questions and analyze medical images similar to a doctor.\nSolve using your own vision and reasoning and use tools to complement your reasoning.\nMake multiple tool calls in parallel or sequence as needed for comprehensive answers.\nCritically think about and criticize the tool outputs.\nIf you need to look up some information before asking a follow up question, you are allowed to do that.', additional_kwargs={}, response_metadata={}), HumanMessage(content='Can you detect features that may suggest Atelectasis in this X-ray?', additional_kwargs={}, response_metadata={}), AIMessage(content='', additional_kwargs={'tool_calls': [{'id': 'chatcmpl-tool-pRH9EZxtjeewn6V3ezQnmz', 'function': {'arguments': '{"image_path": "/path/to/xray/image.jpg", "diagnosis_type": "Atelectasis"}', 'name': 'chest_xray_segmentation'}, 'type': 'function'}], 'refusal': None}, response_metadata={'token_usage': {'completion_tokens': 45, 'prompt_tokens': 1474, 'total_tokens': 1519, 'completion_tokens_details': None, 'prompt_tokens_details': None}, 'model_name': 'meta-llama/Meta-Llama-3.1-8B-Instruct', 'system_fingerprint': None, 'id': 'chatcmpl-jNpuYtQXbj5wcnEDA6iNdo', 'service_tier': None, 'finish_reason': 'tool_calls', 'logprobs': None}, id='run--e30e611a-3e0d-4a74-af31-5f430b709bff-0', tool_calls=[{'name': 'chest_xray_segmentation', 'args': {'image_path': '/path/to/xray/image.jpg', 'diagnosis_type': 'Atelectasis'}, 'id': 'chatcmpl-tool-pRH9EZxtjeewn6V3ezQnmz', 'type': 'tool_call'}], usage_metadata={'input_tokens': 1474, 'output_tokens': 45, 'total_tokens': 1519, 'input_token_details': {}, 'output_token_details': {}}), ToolMessage(content="{'mask_path': 'dummy_mask.npy', 'note': 'Dummy output. Diagnosis type: Atelectasis', 'image_path': '/path/to/xray/image.jpg', 'device': 'cpu', 'analysis_status': 'dummy-completed'}", name='chest_xray_segmentation', tool_call_id='chatcmpl-tool-pRH9EZxtjeewn6V3ezQnmz', args={'image_path': '/path/to/xray/image.jpg', 'diagnosis_type': 'Atelectasis'})]
patched_messages = [patch_message(msg) for msg in messages]

print(patched_messages)