"""Unique supervisor label for a retried reader. Preserve the original failed import log."""
import sys
import projected2
if __name__=='__main__':
    assert sys.argv[1:] == ['ReadProj','ReplayG','gemma','ProjectG']
    projected2.read(*sys.argv[2:])