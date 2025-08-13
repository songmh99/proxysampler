import os
os.environ["CUDA_VISIBLE_DEVICES"] = "2"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import tensorflow as tf
import tensorflow_hub as hub
import tensorflow_text as text
import pickle

import time
import numpy as np
from rdmprx import build_classifier_model, get_onehot_label, get_token, get_init_data, updata_data, top_k_recall,  get_informativeness 
from sklearn.cluster import KMeans
from sklearn.neighbors import NearestNeighbors
import copy


pkl_p = '../data/processed_data.pkl'
with open(pkl_p, 'rb') as r:
    ds = pickle.load(r)
    
all_inp = ds['train']['inp']
all_label = ds['train']['label']
all_encode = ds['train']['enc']

validation_inp = ds['validation']['inp']
validation_label = ds['validation']['label']
validation_encode = ds['validation']['enc']

test_inp = ds['test']['inp']
test_label = ds['test']['label']
test_encode = ds['test']['enc']

def test_acc(model,data_ds,label,batch_size=64):
    predict = model.predict(data_ds,verbose=1)
    y_pred = predict[:,:]
    res = tf.keras.metrics.categorical_accuracy(label, y_pred)
    total = len(res)
    correct = np.sum(res)
    acc = 100.0*correct/total
    return acc

from tensorflow.keras.callbacks import ModelCheckpoint, TensorBoard, EarlyStopping, ReduceLROnPlateau
tb_p = 'cal-model-saved/prx-pipe/0/'
model_p = 'cal-model-saved/prx-pipe/0.hdf5'
if not os.path.exists(os.path.dirname(model_p)):
    os.makedirs(os.path.dirname(model_p))
chechpoint = ModelCheckpoint(model_p, verbose=1, save_best_only=True, period=1, monitor='val_categorical_accuracy')
tensorboard = TensorBoard(log_dir=tb_p)
callbacks = [chechpoint, tensorboard]

train_data, pool_data = get_init_data(all_inp, all_label, all_encode, 50)
cls_model = build_classifier_model()
# opt = tf.keras.optimizers.RMSprop(learning_rate=0.0001)
opt = tf.keras.optimizers.Adam(learning_rate=0.0001)
cls_batch_size = 64
cls_model.compile(optimizer=opt, loss=tf.keras.losses.CategoricalCrossentropy(), metrics=[tf.keras.metrics.CategoricalAccuracy()])
cls_model.fit(x=train_data['inp'], y=train_data['lab'], epochs=5, batch_size=cls_batch_size, validation_data=(validation_inp,validation_label),callbacks=callbacks)
cls_model.load_weights(model_p)


def proxy():
    inp = tf.keras.layers.Input(shape=(512,))
    x = tf.keras.layers.Dropout(0.1)(inp)
    x = tf.keras.layers.Dense(128, activation='relu')(x)
    x = tf.keras.layers.Dense(32, activation='relu')(x)
    x = tf.keras.layers.Dense(1, activation='sigmoid')(x)
    return tf.keras.Model(inp, x)


val_info_lab = get_informativeness(cls_model, validation_inp)
tst_info_lab = get_informativeness(cls_model, test_inp)

proxy_little_num = -1
prx1 = proxy()
opt2 = tf.keras.optimizers.RMSprop(learning_rate=0.0001)
prx1.compile(optimizer=opt2, loss='binary_crossentropy', metrics=['mae'])
batch_size = 32
prx1.fit(x=validation_encode[:proxy_little_num], y=val_info_lab[:proxy_little_num], epochs=20, batch_size=batch_size, validation_data=(test_encode,tst_info_lab))

W = 2
q = 0.2
N0 = 15
candidate_num = 30000

num_rounds = 20
sample_num = 50
time_cls_train,time_cls_select = [],[]
pool_len_l = []
cls_acc_l, prx_top_sample_num_recall_l,prx_top_half_recall_l, trn_prx_top_half_recall_l, trn_prx_top_sample_num_recall_l  = [],[],[],[],[]
cls_acc=test_acc(cls_model,test_inp,test_label)
cls_acc_l.append(cls_acc)
print(f'=====================================\n   cls_acc = {cls_acc}')
time_cls_train,time_cls_select,time_proxy_train,time_proxy_select = [],[],[],[]

for i in range(num_rounds):
    i += 1
    
    select_model = build_classifier_model()
    select_model.set_weights(cls_model.get_weights())
    select_acc=test_acc(select_model,test_inp,test_label)
    print(f'====== select_model ============\n   select_acc = {select_acc}')   
    window_len = len(pool_data['inp']) // W
    delete_num = int(len(pool_data['inp']) * q)//W
    select_time = 0
    for w in range(W):
        print(f'!!!!!! {w}')

        if w != W-1:
            sample_pool_num = sample_num//W
            begin = w*window_len
            end = (w+1)*window_len
        else:
            sample_pool_num = sample_num-w*(sample_num//W)
            begin = w*window_len
            end = len(pool_data['inp'])

        tp1 = time.time()
        w_pool_idx = copy.deepcopy(pool_data['idx'][begin:end])
        w_pool_inp = copy.deepcopy(pool_data['inp'][begin:end])
        w_pool_lab = copy.deepcopy(pool_data['lab'][begin:end])
        w_pool_enc = copy.deepcopy(pool_data['enc'][begin:end])
        if w == 0:
            train_idx = copy.deepcopy(train_data['idx'])
            train_inp = copy.deepcopy(train_data['inp'])
            train_lab = copy.deepcopy(train_data['lab'])
            train_enc = copy.deepcopy(train_data['enc'])
            
            train_idx0 = copy.deepcopy(train_data['idx'])
            train_inp0 = copy.deepcopy(train_data['inp'])
            train_lab0 = copy.deepcopy(train_data['lab'])
            train_enc0 = copy.deepcopy(train_data['enc'])
        print("-- before delete--  len(train_inp), len(w_pool_idx)  ----- : ", len(train_inp), len(w_pool_idx))
        print('-- delete_num -- : ',delete_num)
        
        pool_info_prd = prx1.predict(w_pool_enc)
        sorted_id = sorted(range(len(pool_info_prd)), key=lambda k: pool_info_prd[k], reverse=True)  # uncertainty 从大到小排序的 id
        query_id = sorted_id[:sample_num]
    
        tp2 = time.time()
        timeps = tp2 - tp1
        select_time = select_time + timeps

        # pooling：
        if i <= N0:
            del_pooling_id = copy.deepcopy(sorted_id[-delete_num:])
            del_query_id = copy.deepcopy(query_id)
            delete_id = del_pooling_id + del_query_id
        else:
            del_query_id = copy.deepcopy(query_id)
            delete_id = del_query_id          
            
        # update data
        add_idx = w_pool_idx[query_id]
        add_inp = w_pool_inp[query_id]
        add_lab = w_pool_lab[query_id]
        add_enc = w_pool_enc[query_id]
        
        train_num = len(train_data['idx'])
        train_num_step = train_num//W
        if w != W-1:
            train_num_begin = w*train_num_step
            train_num_end = (w+1)*train_num_step
        else:
            train_num_begin = w*train_num_step
            train_num_end = train_num  
        pipe_train_idx =  np.hstack((train_idx0[train_num_begin:train_num_end], add_idx))   
        pipe_train_inp =  np.hstack((train_inp0[train_num_begin:train_num_end], add_inp))  
        pipe_train_lab =  np.vstack((train_lab0[train_num_begin:train_num_end], add_lab))  
        pipe_train_enc =  np.vstack((train_enc0[train_num_begin:train_num_end], add_enc))  
        

        train_idx = np.hstack((train_idx, add_idx))
        train_inp = np.hstack((train_inp, add_inp))
        train_lab = np.vstack((train_lab, add_lab))
        train_enc = np.vstack((train_enc, add_enc))

        w_pool_idx = np.delete(w_pool_idx, delete_id, axis=0)
        w_pool_inp = np.delete(w_pool_inp, delete_id, axis=0)
        w_pool_lab = np.delete(w_pool_lab, delete_id, axis=0)
        w_pool_enc = np.delete(w_pool_enc, delete_id, axis=0)  
        
        
        if w == 0 :
            pool_idx = copy.deepcopy(w_pool_idx)
            pool_inp = copy.deepcopy(w_pool_inp)
            pool_lab = copy.deepcopy(w_pool_lab)
            pool_enc = copy.deepcopy(w_pool_enc)
        else:
            pool_idx = np.hstack((pool_idx, w_pool_idx))
            pool_inp = np.hstack((pool_inp, w_pool_inp))
            pool_lab = np.vstack((pool_lab, w_pool_lab))
            pool_enc = np.vstack((pool_enc, w_pool_enc))    
        
        print("-- after delete--  len(train_inp), len(w_pool_idx)  -----", len(train_inp), len(w_pool_idx))
        tc1 = time.time()
        ch = cls_model.fit(x=pipe_train_inp, y=pipe_train_lab, epochs=5, batch_size=cls_batch_size, validation_data=(validation_inp,validation_label),callbacks=callbacks)
        tc2 = time.time()
        timect = tc2 - tc1
        cls_model.load_weights(model_p)
        cls_acc=test_acc(cls_model,test_inp,test_label)
        print(f'========== cls_model ==================\n   cls_acc = {cls_acc}')
        select_acc=test_acc(select_model,test_inp,test_label)
        print(f'====== select_model ============\n   select_acc = {select_acc}')           
    print(f" ---  round {i}, len(pool_idx) --- : {len(pool_idx)}")   
    pool_len_l.append(len(pool_idx))
    new_train_d = {
        'idx': train_idx,
        'inp': train_inp,
        'lab': train_lab,
        'enc': train_enc,
    }
    new_pool_d = {
        'idx': pool_idx,
        'inp': pool_inp,
        'lab': pool_lab,
        'enc': pool_enc,
    }        
        
    # train_data, pool_data = updata_data(query_id, train_data, pool_data)
    train_data, pool_data = copy.deepcopy(new_train_d), copy.deepcopy(new_pool_d)
    # print(" ***************  len(train_data['inp'], len(pool_data['inp'])  **************", len(train_data['inp']), len(pool_data['inp']))
    ####### evaluate :
    cls_acc = test_acc(cls_model,test_inp,test_label)
    cls_acc_l.append(cls_acc)
    print(f'=======   {i} round : {cls_acc} ======')
    print(f"-------   {i} round , {W} pipeline cls_train_time: {timect}")
    print(f"-------   {i} round , {W} pipeline time_prx_select: {select_time}")
    time_cls_train.append(timect)
    time_cls_select.append(select_time)
    
    val_info_lab = cal(cls_model,train_data['inp'], validation_inp)
    tst_info_lab = cal(cls_model,train_data['inp'], test_inp)

    tp3 = time.time()
    ph = prx1.fit(x=validation_encode[:proxy_little_num], y=val_info_lab[:proxy_little_num], epochs=20, batch_size=batch_size, validation_data=(test_encode,tst_info_lab))
    tp4 = time.time()
    timept = tp4 - tp3
    
    val_prx_prd_info = prx1.predict(validation_encode).squeeze().tolist()
    tst_prx_prd_info = prx1.predict(test_encode).squeeze().tolist()

    prx_top_half_recall = top_k_recall(tst_info_lab.squeeze().tolist(), tst_prx_prd_info, 1000)
    prx_top_sample_num_recall = top_k_recall(tst_info_lab.squeeze().tolist(), tst_prx_prd_info, sample_num)
    prx_top_half_recall_l.append(prx_top_half_recall)
    prx_top_sample_num_recall_l.append(prx_top_sample_num_recall)

    trn_prx_top_half_recall = top_k_recall(val_info_lab.squeeze().tolist(), val_prx_prd_info, 1000)
    trn_prx_top_sample_num_recall = top_k_recall(val_info_lab.squeeze().tolist(), val_prx_prd_info, sample_num)
    trn_prx_top_half_recall_l.append(trn_prx_top_half_recall)
    trn_prx_top_sample_num_recall_l.append(trn_prx_top_sample_num_recall)

    time_proxy_select.append(timeps)
    time_proxy_train.append(timept)
print('cls_acc_l = ', cls_acc_l)
print('train(val set)_prx_top_1/2_recall_l = ' , trn_prx_top_half_recall_l)
print('train_prx_top_sample_num_recall_l = ' , trn_prx_top_sample_num_recall_l)
print('prx(test set)_top_1/2_recall_l = ' , prx_top_half_recall_l)
print('prx_top_sample_num_recall_l = ' , prx_top_sample_num_recall_l)
print('time_cls_train = ' , time_cls_train)
print('time_proxy_select = ' , time_proxy_select)
print('time_proxy_train = ' , time_proxy_train)
