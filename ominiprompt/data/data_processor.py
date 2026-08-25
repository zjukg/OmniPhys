import pandas as pd
import csv
import os
from tqdm import tqdm
import numpy as np

class DataProcessor:
    def __init__(self, optimizer_core, base_path, logger):
        self.optimizer_core = optimizer_core
        self.base_path = base_path
        self.logger = logger

    def get_data_score(self, init_data, data_path, gen_images_model, dataname):
        query_base_path= os.path.join(data_path, gen_images_model,"queries")
        query_file_path = os.path.join(data_path, gen_images_model+"_all_queries.csv")

        query_hpsv2_score = {}
        query_phy_score = {}

        all_que_hpsv2 = []
        all_que_phy = []
        
        df = pd.read_csv(query_file_path)

        for index, row in df.iterrows():
            query_hpsv2_score[row['query']]= row['query_hpsv2_score']
            query_phy_score[row['query']] = row['query_phy_score']

        for t_data in tqdm(init_data, desc=f"Processing {dataname} data", total=len(init_data)):
            query = t_data['query']

            que_image_path = os.path.join(query_base_path, f"{query}.png")

            que_hpsv2_score = query_hpsv2_score[query]
            norm_que_hpsv2_score = self.optimizer_core.get_normalize_hpsv2(que_hpsv2_score)

            que_phy_score = query_phy_score[query]

            all_scores = norm_que_hpsv2_score + que_phy_score
            all_que_hpsv2.append(que_hpsv2_score)
            all_que_phy.append(que_phy_score)
                 

            if dataname == 'train': 
                self.optimizer_core.update_history(query=query, prompt=self.optimizer_core.system_prompt_var.value, response=query,image_path=que_image_path, score=all_scores, hpsv2_score=norm_que_hpsv2_score, phy_score=que_phy_score, data=self.optimizer_core.train_history)
            elif dataname == 'valid':
                self.optimizer_core.update_history(query=query, prompt=self.optimizer_core.system_prompt_var.value, response=query,image_path=que_image_path, score=all_scores, hpsv2_score=norm_que_hpsv2_score, phy_score=que_phy_score, data=self.optimizer_core.valid_history)
            elif dataname == 'test':
                self.optimizer_core.update_history(query=query, prompt=self.optimizer_core.system_prompt_var.value, response=query,image_path=que_image_path, score=all_scores, hpsv2_score=norm_que_hpsv2_score, phy_score=que_phy_score, data=self.optimizer_core.test_history)

    
        avg_que_hpsv2 = sum(all_que_hpsv2) / len(all_que_hpsv2) if all_que_hpsv2 else 0
        avg_que_phy = sum(all_que_phy) / len(all_que_phy) if all_que_phy else 0
        

        self.logger.info(f"[{dataname}] Avg Que HPSv2: {avg_que_hpsv2:.4f}, Phy: {avg_que_phy:.4f}")
    
    def init_all_datas(self, data, data_path, gen_images_model):
        gen_data_path = os.path.join(data_path, gen_images_model)
        os.makedirs(gen_data_path, exist_ok=True)
        
        query_base_path = os.path.join(gen_data_path, "queries")
        
        os.makedirs(query_base_path, exist_ok=True)

        query_file_path = os.path.join(data_path, gen_images_model+"_all_queries.csv")
        file_exists = os.path.isfile(query_file_path)
        
        all_que_hpsv2 = []
        all_que_phy = []
        

        with open(query_file_path, mode="a", newline='', encoding='utf-8') as csv_file:
            writer = csv.writer(csv_file)
            if not file_exists:
                writer.writerow(["query","query_hpsv2_score","query_phy_score"])

            for t_data in tqdm(data, desc=f"Processing all data", total=len(data)):
                query = t_data['query']
                en_prompt = t_data['expand_prompt']

                que_image_path = os.path.join(query_base_path, f"{query}.png")

                if not os.path.exists(que_image_path):
                    que_image_path = self.optimizer_core.generate_images(query_base_path, query, query)

                que_hpsv2_score, norm_que_hpsv2_score = self.optimizer_core.get_hpsv2_score(query, que_image_path)
                que_phy_score = self.optimizer_core.get_phy_score(en_prompt, que_image_path)
                all_scores = norm_que_hpsv2_score + que_phy_score
                all_que_hpsv2.append(que_hpsv2_score)
                all_que_phy.append(que_phy_score)
                
                writer.writerow([query, que_hpsv2_score, que_phy_score])

        

        self.logger.info(f"processing all datas done !!!")

    
    
    
