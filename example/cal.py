def cal(c_model, t_data, p_data):
    num_neighbor = 10
    # sample_size = 50
    
    embed_module = tf.keras.models.Model(inputs=c_model.get_layer('text').input, outputs=cls_model.get_layer('BERT_encoder').output['pooled_output'])
    un_embed = embed_module.predict(p_data,verbose=1)
    un_probs = cls_model.predict(p_data,verbose=1)
    l_embed = embed_module.predict(t_data,verbose=1)
    l_probs = cls_model.predict(t_data,verbose=1)
    
    # find the nearest neighbors of each unlabeled sample in the labeled set
    print('------- CAL ----------')
    neigh = NearestNeighbors(n_neighbors=num_neighbor)
    print(time.strftime('%Y-%m-%d %H:%M:%S',time.localtime(time.time())))
    neigh.fit(l_embed)
    print(time.strftime('%Y-%m-%d %H:%M:%S',time.localtime(time.time())))
    un_knn = neigh.kneighbors(un_embed,return_distance=False)
    print(time.strftime('%Y-%m-%d %H:%M:%S',time.localtime(time.time())))
    
    #  KLDivLoss
    def kl_divergence(y_true, y_pred):
        return tf.reduce_sum(y_true * tf.math.log(y_true / y_pred))
    kl_score = np.zeros(len(un_probs))
    #  KL score
    for i in range(len(un_probs)):
        kl_score[i] = sum([kl_divergence(un_probs[i], l_probs[j]) for j in un_knn[i]])
    # ind = np.argsort(kl_score)[::-1]
    # query_idx = copy.deepcopy(ind)[:sample_size]
    return kl_score


