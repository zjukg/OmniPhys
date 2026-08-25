
import random
import hpsv2

class Scorer:
    def __init__(self):
        pass

    @staticmethod
    def get_loss(images, origin_prompt):  # generator loss
        result = hpsv2.score(images, origin_prompt, hps_version="v2.0")[0] * 100
        # loss = np.log(result[0]) + np.log(1 - result[1])

        print(f"score:{result}")
        return result

    @staticmethod
    def get_random_loss():
        return random.uniform(0, 1)