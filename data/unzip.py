import glob, os, zipfile,tqdm

def unzip_files(directory):
    '''
    Unzips all zip files in the <specified directory>/patients and extracts them to <specified directory>/Patient_unzip.
    '''
    zip_files = glob.glob(os.path.join(directory, 'patients/*.zip'))
    print(f'Found {len(zip_files)} zip files in {directory}.')
    os.makedirs(os.path.join(directory, 'Patient_unzip'), exist_ok=True)
    for zip_file in tqdm.tqdm(zip_files, desc="Extracting zip files"):
        with zipfile.ZipFile(zip_file, 'r') as zip_ref:
            zip_ref.extractall(os.path.join(directory, 'Patient_unzip'))

if __name__ == '__main__':
    directory = 'data'
    unzip_files(directory)