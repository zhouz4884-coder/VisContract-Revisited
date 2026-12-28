"""Gemma 3n uses Transformers SDPA on the text stack and native timm vision execution."""
import sys,engine2
sys.modules['engine']=engine2
import store
if __name__=='__main__':{'build':store.build,'read':store.read}[sys.argv[1]](*sys.argv[2:])