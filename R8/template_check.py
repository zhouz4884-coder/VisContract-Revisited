import transformers as t,json,sys
from PIL import Image
from prior import plan
for k in sys.argv[1:]:
 m='models/'+plan(k)['repo']
 p=t.AutoProcessor.from_pretrained(m,local_files_only=True,trust_remote_code=False)
 if k in 'BE':p.image_processor.max_soft_tokens=280
 tt=p.tokenizer
 j=[dict(role='user',content=[dict(type='image'),dict(type='text',text='read number')])]
 for n in [1,2]:
    if n==2:j+=[dict(role='assistant',content='27'),dict(role='user',content='How many?')]
    a=p.apply_chat_template(j,add_generation_prompt=True,tokenize=False)
    x=tt(a,add_special_tokens=False).input_ids
    args=p(text=[a],images=[Image.new('RGB',(1024,768),'white')],return_tensors='pt');y=args['input_ids'][0].tolist()
    print(k,repr(a),x, y[:8],y[-len(x):],flush=True)