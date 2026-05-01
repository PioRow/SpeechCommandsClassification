import os
from src.src_utils import all_classes
import shutil
from src.src_utils import  SEED
import torchaudio
import torch
import splitfolders
def preprocess_data(path="data",):
    audio_path = os.path.join(path, "audio")
    unknown_path = os.path.join(audio_path, "unknown")
    silence_path = os.path.join(audio_path, "silence")
    if not os.path.exists(unknown_path):
        os.mkdir(unknown_path)
    if not os.path.exists(silence_path):
        os.mkdir(silence_path)


    for f in os.listdir(audio_path):

        if f in all_classes:
            continue
        elif f in ['unknown', 'silence','_background_noise_']:
            continue
        else:
            src_path = os.path.join(audio_path, f)
            move_files(src_path, unknown_path, f)
            os.removedirs(src_path)
    silence_source=os.path.join(audio_path,"_background_noise_")
    silence_preprocess(silence_path,silence_source)
    #shutil.rmtree(silence_source)

def move_files(source, destination,source_prefix):
    for f in os.listdir(source):
        new_f = os.path.join(destination, source_prefix + f)
        shutil.move(os.path.join(source, f),new_f)

def silence_preprocess(silence_path,silence_source):

    for f in os.listdir(silence_source):
        if f.split('.')[-1]!='wav':
            continue
        print(f)
        f_path=os.path.join(silence_source, f)
        waveform, sr = torchaudio.load(f_path)
        sampl_per_chunk=int(sr*1)
        step=int(sr*0.1)
        total_samples=waveform.size(1)
        print(sampl_per_chunk)
        print(total_samples)
        for i in range(0, total_samples-sampl_per_chunk+1, step):
            chunk = waveform[:, i:i + sampl_per_chunk]
            rev_chunk = torch.flip(chunk, dims=[1])
            if chunk.size(1)<sampl_per_chunk:
                continue
            new_f = f.split('.')[0]+'_'+str(i//step)+'.wav'
            rev_f= f.split('.')[0]+'_'+str(i//step)+'rev'+'.wav'
            new_f_path = os.path.join(silence_path, new_f)
            rev_f_path = os.path.join(silence_path, rev_f)
            torchaudio.save(rev_f_path, rev_chunk,sr)
            torchaudio.save(new_f_path, chunk,sr)
        #os.remove(f_path)


def split_data(path="data"):
    src_path = os.path.join(path, "audio")
    dest_path = os.path.join(path, "processed")
    splitfolders.ratio(src_path, output=dest_path,
                       seed=SEED, ratio=(.8, .1, .1), group_prefix=None, group=None,
                       formats=None, move=False, shuffle=True)
if __name__ == "__main__":
    preprocess_data()
    split_data()