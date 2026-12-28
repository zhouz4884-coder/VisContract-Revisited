"""Same synthetic lag checks, using Gemma3n's text-only SDPA override."""
import sys,engine2
sys.modules['engine']=engine2
import late2
if __name__=='__main__':late2.main()