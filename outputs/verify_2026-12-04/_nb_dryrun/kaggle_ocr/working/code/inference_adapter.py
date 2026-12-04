def load_model_and_processor(adapter_dir, base_model_id):
    return ('stub-model', 'stub-processor', 'cpu')
def transcribe_image(model, processor, device, image_path):
    return 'STUB ' + image_path.replace('\\', '/').rsplit('/', 1)[-1]
