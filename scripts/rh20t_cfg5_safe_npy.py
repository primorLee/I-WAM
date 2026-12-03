"""Read the RH20T NumPy subset with a non-executing opcode interpreter.

This does not invoke pickle, GLOBAL functions, __setstate__, or arbitrary code.
Only primitive containers, numeric byte buffers, and symbolic NumPy array/dtype
states are accepted. Unknown opcodes and symbols are rejected.
"""
from __future__ import annotations
from dataclasses import dataclass
import io, pickletools, re
from pathlib import Path
import numpy as np

@dataclass
class Symbol:
    name: str
@dataclass
class DType:
    code: str
    order: str='='
@dataclass
class Array:
    value: object=None

ALLOWED={'numpy.core.multiarray _reconstruct','numpy._core.multiarray _reconstruct',
         'numpy ndarray','numpy dtype','numpy.core.multiarray scalar','numpy._core.multiarray scalar'}
MARK=object()

def dtype_numpy(d):
    if not isinstance(d,DType) or not re.fullmatch(r'[biufc]\d+',d.code): raise ValueError('Numeric dtype required')
    return np.dtype(d.order+d.code)

def decode(payload):
    stack=[];memo={}
    def mark():
        idx=next(i for i in range(len(stack)-1,-1,-1) if stack[i] is MARK)
        values=stack[idx+1:];del stack[idx:];return values
    for op,arg,pos in pickletools.genops(payload):
        n=op.name
        if n in ('PROTO','FRAME'): continue
        if n=='MARK':stack.append(MARK)
        elif n=='STOP':
            if len(stack)!=1:raise ValueError('Invalid final stack')
            return primitive(stack[0])
        elif n in ('BININT','BININT1','BININT2','LONG','LONG1','LONG4','INT','BINFLOAT','FLOAT','UNICODE','BINUNICODE','SHORT_BINUNICODE','BINUNICODE8','BINSTRING','SHORT_BINSTRING','BINBYTES','SHORT_BINBYTES','BINBYTES8'): stack.append(arg)
        elif n=='NONE':stack.append(None)
        elif n=='NEWTRUE':stack.append(True)
        elif n=='NEWFALSE':stack.append(False)
        elif n=='EMPTY_TUPLE':stack.append(())
        elif n=='EMPTY_LIST':stack.append([])
        elif n=='EMPTY_DICT':stack.append({})
        elif n=='TUPLE':stack.append(tuple(mark()))
        elif n=='LIST':stack.append(mark())
        elif n in ('TUPLE1','TUPLE2','TUPLE3'):
            count=int(n[-1]);v=tuple(stack[-count:]);del stack[-count:];stack.append(v)
        elif n=='APPEND':v=stack.pop();stack[-1].append(v)
        elif n=='APPENDS':v=mark();stack[-1].extend(v)
        elif n=='SETITEM':v=stack.pop();k=stack.pop();stack[-1][k]=v
        elif n=='SETITEMS':
            v=mark()
            if len(v)%2:raise ValueError('Odd dict values')
            for i in range(0,len(v),2):stack[-1][v[i]]=v[i+1]
        elif n in ('BINPUT','LONG_BINPUT','PUT'):memo[int(arg)]=stack[-1]
        elif n=='MEMOIZE':memo[len(memo)]=stack[-1]
        elif n in ('BINGET','LONG_BINGET','GET'):stack.append(memo[int(arg)])
        elif n in ('GLOBAL','STACK_GLOBAL'):
            if n=='STACK_GLOBAL':name=stack.pop();module=stack.pop();arg=module+' '+name
            if arg not in ALLOWED:raise ValueError('Forbidden symbolic global '+arg)
            stack.append(Symbol(arg))
        elif n=='REDUCE':
            args=stack.pop();sym=stack.pop()
            if not isinstance(sym,Symbol):raise ValueError('Invalid symbolic reduce')
            if sym.name=='numpy dtype':
                if len(args)!=3 or not re.fullmatch(r'[biufcOUVS]\d+',args[0]):raise ValueError('Unsupported dtype')
                stack.append(DType(args[0]))
            elif sym.name.endswith(' _reconstruct'):
                if not isinstance(args[0],Symbol) or args[0].name!='numpy ndarray':raise ValueError('Unsupported ndarray')
                stack.append(Array())
            elif sym.name.endswith(' scalar'):
                d,b=args;stack.append(np.frombuffer(b,dtype=dtype_numpy(d),count=1)[0].item())
            else:raise ValueError('Forbidden symbolic reduce '+sym.name)
        elif n=='BUILD':
            state=stack.pop();obj=stack[-1]
            if isinstance(obj,DType):
                if not isinstance(state,tuple) or len(state)!=8 or state[1] not in ('<','>','=','|'):raise ValueError('Unsupported dtype state')
                obj.order=state[1]
            elif isinstance(obj,Array):
                version,shape,d,fortran,data=state
                if version!=1 or not isinstance(shape,tuple):raise ValueError('Unsupported array state')
                if d.code.startswith('O'):
                    if not isinstance(data,list):raise ValueError('Object data must be primitive list')
                    obj.value=data[0] if shape==() else data
                else:
                    dtype=dtype_numpy(d);count=int(np.prod(shape)) if shape else 1
                    if count<0 or count*dtype.itemsize!=len(data):raise ValueError('Invalid numeric buffer size')
                    obj.value=np.frombuffer(data,dtype=dtype).reshape(shape,order='F' if fortran else 'C').tolist()
            else:raise ValueError('Unsupported BUILD state')
        else:raise ValueError(f'Unsupported opcode {n} at {pos}')
    raise ValueError('Missing STOP')

def primitive(v):
    if isinstance(v,Array):return primitive(v.value)
    if isinstance(v,dict):return {k:primitive(x) for k,x in v.items()}
    if isinstance(v,list):return [primitive(x) for x in v]
    if isinstance(v,tuple):return tuple(primitive(x) for x in v)
    if isinstance(v,(str,int,float,bool,bytes)) or v is None:return v
    raise ValueError('Nonprimitive final value '+str(type(v)))

def read_npy(path):
    with Path(path).open('rb') as f:
        version=np.lib.format.read_magic(f)
        if version==(1,0):shape,fortran,dtype=np.lib.format.read_array_header_1_0(f)
        elif version==(2,0):shape,fortran,dtype=np.lib.format.read_array_header_2_0(f)
        else:raise ValueError('Unsupported NPY version')
        if dtype.hasobject:return decode(f.read())
    return np.load(path,allow_pickle=False).tolist()


def color_timestamps(path):
    """Keep the original RGB acquisition clock in numeric and cfg5 containers."""
    values=read_npy(path)
    if isinstance(values,dict):
        if 'color' not in values:raise ValueError('Timestamp dictionary has no color clock')
        values=values['color']
    clock=np.asarray(values,dtype=np.float64).reshape(-1)
    if not len(clock) or not np.isfinite(clock).all():raise ValueError('Invalid source color timestamps')
    return clock
